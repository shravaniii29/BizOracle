"""The API's error type and response envelopes. Pure Python (no FastAPI import), so the services can use it."""


class ApiError(Exception):
    """An error the API returns as {"ok": false, "error": {...}} with an HTTP status. Messages must be safe to show:
    no secrets, no internal exception text."""

    def __init__(self, status: int, error_type: str, message: str, parameter=None, allowed=None, data=None):
        super().__init__(message)
        self.status, self.type, self.message = int(status), error_type, message
        self.parameter, self.allowed, self.data = parameter, allowed, data

    @classmethod
    def from_tool(cls, error: dict) -> "ApiError":
        """A tool's structured error (analytics.tools.call_tool): an unknown KPI or tool is 404, anything else 422."""
        error = error if isinstance(error, dict) else {}
        kind = str(error.get("type") or "invalid_request")
        status = 404 if kind in ("unknown_kpi", "unknown_tool") else 422
        return cls(status, kind, str(error.get("message") or "invalid request"), error.get("parameter"),
                   error.get("allowed"))

    def envelope(self) -> dict:
        error = {"type": self.type, "message": self.message}
        if self.parameter is not None:
            error["parameter"] = self.parameter
        if self.allowed is not None:
            error["allowed"] = list(self.allowed)[:100]
        out = {"ok": False, "error": error}
        if self.data is not None:
            out["data"] = self.data
        return out


def ok(data, **meta) -> dict:
    """The success envelope."""
    out = {"ok": True, "data": data}
    if meta:
        out["meta"] = meta
    return out
