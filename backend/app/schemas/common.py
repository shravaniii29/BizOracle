"""Response envelopes (for validation of requests and for the OpenAPI documentation)."""

from typing import Any

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    type: str = Field(description="machine-readable error type, e.g. invalid_parameter, not_found")
    message: str
    parameter: str | None = None
    allowed: list[Any] | None = None


class OkResponse(BaseModel):
    ok: bool = True
    data: Any = None
    meta: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    ok: bool = False
    error: ErrorBody
    data: Any = None


ERROR_RESPONSES = {400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
                   422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}, 503: {"model": ErrorResponse}}
