"""API routes (all under /api)."""

from fastapi import Request

from backend.app.errors import ApiError


def app_state(request: Request):
    return request.app.state.bizoracle


def dashboard_service(request: Request):
    state = app_state(request)
    if state.dashboard is None:
        raise ApiError(503, "data_unavailable", state.data_error or "The dataset is not loaded")
    return state.dashboard


def analyst_service(request: Request):
    state = app_state(request)
    if state.analyst is None:
        reason = state.data_error if state.dataset is None else state.database_error
        raise ApiError(503, "analyst_unavailable", reason or "The Analyst is not available")
    return state.analyst
