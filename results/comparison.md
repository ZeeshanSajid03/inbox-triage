| Model | Test accuracy (95% range) | Macro F1 | Priority accuracy | Fraud recall | Fraud precision | One message, median (ms) | Size (MB) | Training |
|---|---|---|---|---|---|---|---|---|
| scikit-learn | 95.4% (94.6 to 96.1) | 95.2% | 97.3% | 91.8% | 93.8% | 0.7 | 1.6 | 3 s on laptop CPU |
| Keras BiLSTM | 94.3% (93.4 to 95.1) | 94.0% | 96.6% | 94.6% | 88.0% | 239.4 | 8.7 | 59 s on laptop CPU |
| PyTorch DistilBERT | 96.6% (96.0 to 97.2) | 96.4% | 98.3% | 94.6% | 95.7% | 23.3 | 268.6 | 118 s on Colab (Tesla T4) |
