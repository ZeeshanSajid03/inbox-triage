# Smart Inbox Triage System

Reads customer messages, classifies each one into a **category** and a **priority** with a fine tuned language model, and automates the follow up with n8n. Urgent messages trigger a Discord alert, uncertain ones are sent for human review, and every message is logged to Google Sheets.

The project also compares **scikit-learn, TensorFlow/Keras and PyTorch** on the same task, with the same data split and the same metrics, so the choice of the final model is based on evidence.

## Highlights

- Three text classifiers compared fairly: TF-IDF with Logistic Regression, Keras Embedding with BiLSTM, and a fine tuned DistilBERT (PyTorch).
- Best model: DistilBERT with **96.6% test accuracy** and **98.3% priority accuracy**, about 23 ms per message on a laptop CPU.
- Served through a **FastAPI** service in **Docker**, with a confidence based `needs_review` flag.
- **n8n** workflow with routing, Discord alerts and a Google Sheets log.
- Results include 95% ranges, fraud precision and recall, speed and model size, all measured on the same laptop.

## Architecture

```mermaid
flowchart LR
    A["Incoming message (webhook)"] --> B["n8n workflow"]
    B --> C["FastAPI service (Docker)"]
    C --> D["Model: DistilBERT or scikit-learn"]
    D --> C
    C --> B
    B --> E{"Route"}
    E -->|"High priority"| F["Discord urgent alert"]
    E -->|"Low confidence"| G["Discord review request"]
    E -->|"Everything else"| H["Log only"]
    B --> I["Google Sheets log (every message)"]
```

![n8n workflow](docs/n8n-workflow.png)

### Routing rules

| Condition | Route | Action |
|---|---|---|
| The predicted category has high priority | `urgent_alert` | Discord urgent alert |
| Not high priority, and model confidence is below 0.60 | `manual_review` | Discord "review needed" message |
| Everything else | `log_only` | Logged only |

Every message is also appended to the Google Sheets log, whatever its route.

### Categories and priorities

The 77 intents of the Banking77 dataset are grouped into 6 categories. The priority is a fixed business rule for each category, not something the dataset provides.

| Category | Priority | Examples |
|---|---|---|
| `fraud_and_security` | high | lost or stolen card, compromised card, unrecognised payment |
| `payments_and_charges` | medium | declined payment, refunds, extra charges |
| `transfers` | medium | failed or pending transfer |
| `top_ups` | medium | top up failed, top up limits |
| `card_services` | low | card delivery, activate card, PIN |
| `account_and_identity` | low | verify identity, edit personal details, close account |

## Results

All scores are on the official Banking77 test set (3,080 messages), used only for the final evaluation. Speed was measured on a laptop with an Intel Core i5-8365U CPU and 16 GB RAM, no GPU.

| Model | Test accuracy (95% range) | Macro F1 | Priority accuracy | Fraud recall | Fraud precision | One message, median (ms) | Size (MB) | Training |
|---|---|---|---|---|---|---|---|---|
| scikit-learn | 95.4% (94.6 to 96.1) | 95.2% | 97.3% | 91.8% | 93.8% | 0.7 | 1.6 | 3 s on laptop CPU |
| Keras BiLSTM | 94.3% (93.4 to 95.1) | 94.0% | 96.6% | 94.6% | 88.0% | 239.4 | 8.7 | 59 s on laptop CPU |
| PyTorch DistilBERT | **96.6%** (96.0 to 97.2) | **96.4%** | **98.3%** | 94.6% | **95.7%** | 23.3 | 268.6 | 118 s on Colab (Tesla T4) |

![Quality comparison](results/quality_comparison.png)
![Quality versus speed](results/quality_vs_speed.png)

### What the results say

- **DistilBERT is the most accurate model.** Its lead over Keras is clear. Its lead over scikit-learn is about 1 point, and the 95% ranges barely overlap, so it is probably real but small.
- **scikit-learn is a very strong baseline.** It is about 35 times faster and 170 times smaller than DistilBERT, with only about 1 point less accuracy. That is why the API can switch to it with one setting.
- **Keras was the weakest and slowest here.** Part of its 239 ms comes from calling the model directly for each message. A tuned serving setup would be faster, but it would not change the ranking.
- **Fraud detection:** DistilBERT has both high recall (94.6%) and high precision (95.7%). Keras finds as many fraud messages but raises more false alarms.
- 23 ms per message is fast enough for inbox automation.

![DistilBERT confusion matrix](models/pytorch_confusion_matrix.png)

### How the comparison was done

- Same stratified train and validation split for every model (15% validation, fixed random seed).
- The same class weighting, so the small fraud class gets enough attention.
- The best DistilBERT epoch was chosen on validation macro F1. The test set was used once for the final scores.
- Speed is the median of 200 single message predictions after a warm up, measured on the same laptop for all three models.
- The 95% accuracy range comes from resampling the test set 1,000 times (bootstrap).
- Each model was trained once, so very small differences are within noise.

## Alerts and logging

![Discord alerts](docs/discord-alert.png)
![Google Sheets log](docs/google-sheet-log.png)

## Quick start

### 1. Run the API without any training

The light scikit-learn model is included in the repo, so this works right after cloning.

```bash
git clone https://github.com/ZeeshanSajid03/inbox-triage.git
cd inbox-triage
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements-api.txt
TRIAGE_MODEL=sklearn uvicorn api.main:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell, set the model first with `$env:TRIAGE_MODEL="sklearn"`, then run the `uvicorn` command.

To use the best model (DistilBERT):

1. Download `pytorch_distilbert.zip` from the [v1.0 release](https://github.com/ZeeshanSajid03/inbox-triage/releases/tag/v1.0).
2. Unzip it so you have the folder `models/pytorch_distilbert`.
3. Run `pip install torch`, then start the API without the `TRIAGE_MODEL` setting.

### 2. Run the API with Docker

```bash
docker compose up -d --build                        # DistilBERT, needs the release download above
TRIAGE_MODEL=sklearn docker compose up -d --build   # works without any download
```

In PowerShell, set `$env:TRIAGE_MODEL="sklearn"` on a separate line first. The API listens on `127.0.0.1:8000` only.

### 3. Try it

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I think someone stole my card and used it in another city"}'
```

PowerShell version:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body '{"text": "I think someone stole my card and used it in another city"}'
```

Interactive documentation is available at `http://127.0.0.1:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Shows the loaded model and the review threshold |
| `POST /predict` | Classifies one message |
| `POST /predict/batch` | Classifies up to 50 messages |

The prediction response contains `text`, `category`, `priority`, `confidence`, `needs_review`, `scores` (one probability per category), `model` and `latency_ms`.

Settings (environment variables): `TRIAGE_MODEL` (`pytorch` or `sklearn`, default `pytorch`) and `CONFIDENCE_THRESHOLD` (default `0.60`).

## n8n workflow setup

1. Start n8n (Docker Desktop must be running):
   ```bash
   cd n8n
   docker compose up -d
   ```
2. Open `http://localhost:5678` and create the local owner account.
3. Create a Google Sheet named `Inbox Triage Log` with these columns in row 1: `received_at, sender, subject, text, category, priority, confidence, needs_review, route, model`.
4. In n8n, create two credentials: a **Discord webhook** (Server Settings, Integrations, Create Webhook) and a **Google Sheets OAuth2** credential (a Google Cloud OAuth client with the Sheets and Drive APIs enabled, redirect URL `http://localhost:5678/rest/oauth2-credential/callback`).
5. Import `n8n/smart-inbox-triage.json` from the workflow menu (Import from file), then select your credentials in the Discord and Google Sheets nodes.
6. Make sure the API is running, then publish the workflow and send a test message:
   ```bash
   curl -X POST http://localhost:5678/webhook/triage \
     -H "Content-Type: application/json" \
     -d '{"sender":"ali@example.com","subject":"Help","text":"I think someone stole my card and used it in another city"}'
   ```

The n8n container reaches the API on the host through `host.docker.internal:8000`.

## Reproduce the training

```bash
pip install -r requirements.txt
python src/prepare_data.py       # downloads Banking77 and builds categories and priorities
python src/train_sklearn.py
python src/train_keras.py
python src/train_pytorch.py      # use a GPU, for example the free Google Colab T4
python src/compare_models.py     # measures all three models on the same machine
```

Use `python src/train_pytorch.py --quick` to check the script on a tiny sample first.

## Project structure

```
inbox-triage/
├── api/                  FastAPI service (schemas, predictor, endpoints)
├── data/processed/       Prepared train and test files
├── docs/                 Screenshots
├── models/               Saved models, metrics and confusion matrices
├── n8n/                  n8n docker compose file and exported workflow
├── results/              Final comparison table and charts
├── src/                  Data preparation, training and comparison scripts
├── Dockerfile
├── docker-compose.yml
├── requirements.txt          Everything for training
└── requirements-api.txt      Only what the API needs
```

## Limitations

- **Narrow domain.** The models learned short English banking messages. A message about something else is still forced into one of the six banking categories, sometimes with very high confidence. In a test, a message about building a website was labelled `account_and_identity` with 97% confidence. The review flag does not catch this. A real system would need an "other" class or out of domain detection.
- **Priority is a fixed rule by category.** The system does not understand urgency from tone or content beyond the category.
- **The review threshold of 0.60 is a starting value** and has not been tuned.
- **Clean test data.** The test set comes from the same source as the training data. Real inboxes have longer and messier messages.
- **No authentication on the API.** It is meant to run locally or inside a private network.
- **Single training run per model**, so very small score differences should not be over interpreted. Training times are not comparable between models because DistilBERT was trained on a cloud GPU.
- Google sign in for a self hosted app in testing mode can expire after about a week and needs to be renewed.

## Ideas for future work

- Add an "other" class and tune the review threshold on real messages.
- Add automated tests and a CI pipeline.
- Add API authentication.
- Speed up DistilBERT with quantization or ONNX.
- Use Gmail or a web form as the input instead of a webhook.

## Dataset and credits

[Banking77](https://huggingface.co/datasets/PolyAI/banking77) by PolyAI (13,083 customer service queries, 77 intents), released under the CC BY 4.0 license. Please confirm the license terms on the dataset page. Dataset paper: Casanueva et al., 2020, "Efficient Intent Detection with Dual Sentence Encoders".