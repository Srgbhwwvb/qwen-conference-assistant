"""HTTP input and output shared by the chat, simulator and grader."""

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation: str = Field(min_length=1, max_length=80)
    request_id: str = Field(min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=12000)
    choice: Literal["accept", "release"] = "accept"
    confirm: str | None = None


class Result(BaseModel):
    status: Literal[
        "answer",
        "clarify",
        "pending",
        "booked",
        "cancelled",
        "denied",
        "unavailable",
        "error",
    ]
    text: str
    sources: list[str] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list, max_length=3)
    pending: str | None = None

    token: str | None = None
    selection: str | None = None
    options: list[str] = Field(default_factory=list)
    kind: str | None = None
    sent_at: float | None = None
    answered_at: float | None = None
    image: str | None = None


class SearchQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=500)
    method: Literal["lexical", "vector", "hybrid"]
    k: int = Field(default=5, ge=1, le=10)
