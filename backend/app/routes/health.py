"""GET /api/health: the application, the dataset, the database and the Analyst (configured or not; never the key)."""

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from backend.app.routes import app_state

router = APIRouter(tags=["health"])


@router.get("/health", summary="Health of the API, data, database and Analyst")
def health(request: Request):
    state = app_state(request)
    data_ok = state.dashboard is not None
    database_ok = state.store is not None and state.database is not None and state.database.ping()
    data = {"loaded": data_ok, "business_id": state.settings.business_id}
    if data_ok:
        start, end = state.dashboard.window()
        data.update(gate=state.dataset.gate, window={"start": start, "end": end})
    else:
        data["error"] = state.data_error
    database = {"ok": database_ok, "backend": state.settings.database_backend,
                "development_fallback": state.settings.database_is_fallback}
    if not database_ok:
        database["error"] = state.database_error or "The database did not answer"
    analyst = {"available": state.analyst is not None,
               "configured": state.analyst.configured() if state.analyst is not None else False}
    healthy = data_ok and database_ok
    body = {"ok": healthy, "data": {"status": "ok" if healthy else "degraded", "data": data, "database": database,
                                    "analyst": analyst}}
    return JSONResponse(status_code=200 if healthy else 503, content=body)
