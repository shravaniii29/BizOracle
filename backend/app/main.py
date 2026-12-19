"""The BizOracle API (S1).

    uvicorn backend.app.main:create_app --factory --reload            (from the project root; docs at /docs)

create_app loads `.env` (python-dotenv), reads the settings, and on startup loads the verified dataset once, opens
the database (creating the two application tables if needed) and prepares the Analyst service. Tests pass their own
settings, dataset, database and chat-client factory.

Errors always use {"ok": false, "error": {"type", "message", "parameter"?}}; internal exceptions are logged on the
server and never returned.
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.config import Settings, load_settings
from backend.app.errors import ApiError
from backend.app.routes import analyst, dashboard, health, ml
from backend.app.state import AppState

log = logging.getLogger("bizoracle.api")
API_VERSION = "0.1.0"
_VALIDATION_LOCATIONS = ("query", "body", "path", "header")


def _error(status: int, error_type: str, message: str, parameter=None) -> JSONResponse:
    return JSONResponse(status_code=status, content=ApiError(status, error_type, message, parameter).envelope())


def _install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, content=exc.envelope())

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        first = errors[0] if errors else {}
        location = [str(part) for part in first.get("loc", ()) if part not in _VALIDATION_LOCATIONS]
        return _error(422, "invalid_request", str(first.get("msg") or "invalid request"),
                      ".".join(location) or None)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        kind = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        message = "not found" if exc.status_code == 404 else str(exc.detail)
        return _error(exc.status_code, kind, message)

    @app.exception_handler(SQLAlchemyError)
    async def database_error(request: Request, exc: SQLAlchemyError):
        log.error("database error on %s: %s", request.url.path, type(exc).__name__)
        return _error(503, "database_unavailable", "The database is not available. Please try again later.")

    @app.exception_handler(Exception)
    async def internal_error(request: Request, exc: Exception):
        log.exception("internal error on %s", request.url.path)
        return _error(500, "internal_error", "Internal server error")


def create_app(settings: Settings | None = None, *, dataset=None, database=None, chat_client_factory=None,
               load_data: bool = True, ml_artifacts_dir=None) -> FastAPI:
    if settings is None:
        from dotenv import load_dotenv

        from core.paths import PROJECT_ROOT
        load_dotenv(PROJECT_ROOT / ".env")
        settings = load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bizoracle.startup()
        try:
            yield
        finally:
            app.state.bizoracle.shutdown()

    # telemetry={"logs": False}: FastAPI 0.165.1 checks for an unconfigured OpenTelemetry logger provider by its
    # module path (opentelemetry._logs._internal), which opentelemetry-api 1.46 moved to opentelemetry.logs, so it
    # wrongly enables request logging and then calls get_logger() with positional arguments 1.46 no longer accepts
    # (TypeError on every request). BizOracle configures no OpenTelemetry, so nothing is lost; tracing and metrics
    # keep FastAPI's defaults.
    app = FastAPI(title="BizOracle API", version=API_VERSION, lifespan=lifespan, telemetry={"logs": False},
                  description="KPIs, dashboard views and the Analyst agent over the verified Fashion Retail data. "
                              "Every figure comes from the analytics tools.")
    app.state.bizoracle = AppState(settings, dataset=dataset, database=database,
                                   chat_client_factory=chat_client_factory, load_data=load_data,
                                   ml_artifacts_dir=ml_artifacts_dir)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                       allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type", "X-Session-Id"])
    _install_error_handlers(app)
    app.include_router(health.router, prefix="/api")
    app.include_router(dashboard.router, prefix="/api")
    app.include_router(analyst.router, prefix="/api")
    app.include_router(ml.router, prefix="/api")
    return app
