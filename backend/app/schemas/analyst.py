"""Analyst chat request."""

from pydantic import BaseModel, Field

from backend.app.services.analyst import MAX_QUESTION_CHARS


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS,
                          description="A business question about the Fashion Retail data")
    conversation_id: str | None = Field(default=None, max_length=64,
                                        description="Continue this conversation; omit to start a new one")
