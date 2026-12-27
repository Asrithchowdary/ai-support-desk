from dataclasses import asdict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ai_support_desk.nlp import preprocess_email

app = FastAPI(title="AI Support Desk")


class EmailIn(BaseModel):
    subject: str = Field(default="", max_length=500)
    body: str = Field(min_length=1, max_length=10000)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/emails/process")
def process_email(email: EmailIn) -> dict:
    try:
        return asdict(preprocess_email(email.subject, email.body))
    except ImportError as exc:  # ML packages missing, e.g. in the slim Docker image
        raise HTTPException(status_code=503, detail="ML packages are not installed in this environment.") from exc