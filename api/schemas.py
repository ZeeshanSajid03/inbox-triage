"""
Defines the shape of the data going in and out of the API.
FastAPI uses these classes to check every request automatically
and to build the documentation page.
"""

from pydantic import BaseModel, Field, field_validator

MAX_TEXT_LENGTH = 2000


def clean_text(value: str) -> str:
    """Remove extra spaces and reject empty or very long messages."""
    value = value.strip()
    if not value:
        raise ValueError("text must not be empty")
    if len(value) > MAX_TEXT_LENGTH:
        raise ValueError(f"text must be at most {MAX_TEXT_LENGTH} characters")
    return value


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        description="The customer message to classify.",
        examples=["I think someone stole my card and used it in another city"],
    )

    @field_validator("text")
    @classmethod
    def check_text(cls, value: str) -> str:
        return clean_text(value)


class BatchRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Between 1 and 50 customer messages.",
    )

    @field_validator("texts")
    @classmethod
    def check_texts(cls, values: list[str]) -> list[str]:
        return [clean_text(value) for value in values]


class PredictionItem(BaseModel):
    text: str
    category: str
    priority: str
    confidence: float
    needs_review: bool
    scores: dict[str, float]


class PredictResponse(PredictionItem):
    model: str
    latency_ms: float


class BatchResponse(BaseModel):
    count: int
    model: str
    latency_ms: float
    results: list[PredictionItem]


class HealthResponse(BaseModel):
    status: str
    model: str
    backend: str
    confidence_threshold: float