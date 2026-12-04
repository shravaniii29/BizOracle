"""Dashboard and KPI endpoints. Each returns the analytics tools' envelopes inside {"ok": true, "data": ...}; the
tools validate every period, filter and KPI (422 for a caller mistake, 404 for an unknown KPI)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from backend.app.errors import ok
from backend.app.routes import dashboard_service
from backend.app.schemas.common import ERROR_RESPONSES, OkResponse
from backend.app.services.dashboard import DashboardService, make_filters

router = APIRouter(tags=["dashboard"], responses=ERROR_RESPONSES)

Service = Annotated[DashboardService, Depends(dashboard_service)]
Start = Annotated[str | None, Query(max_length=10, description="YYYY-MM-DD (default: start of the data)")]
End = Annotated[str | None, Query(max_length=10, description="YYYY-MM-DD (default: end of the data)")]
Kpi = Annotated[str, Query(max_length=64, description="a KPI id from /api/meta")]


def filters(category: Annotated[str | None, Query(max_length=100)] = None,
            subcategory: Annotated[str | None, Query(max_length=100)] = None,
            channel: Annotated[str | None, Query(max_length=100)] = None,
            payment_method: Annotated[str | None, Query(max_length=100)] = None) -> dict:
    return make_filters(category, subcategory, channel, payment_method)


Filters = Annotated[dict, Depends(filters)]


@router.get("/meta", response_model=OkResponse, summary="Data window, filter values and the KPI catalogue")
def meta(service: Service):
    return ok(service.meta())


@router.get("/kpis", response_model=OkResponse, summary="The 56 catalogue KPIs (list_kpis)")
def kpis(service: Service):
    return ok(service.tool("list_kpis", {}))


@router.get("/kpis/{kpi_id}", response_model=OkResponse, summary="One KPI for a period and filters (get_kpi)")
def kpi(kpi_id: str, service: Service, f: Filters, start: Start = None, end: End = None):
    return ok(service.kpi(kpi_id, start, end, f))


@router.get("/dashboard/summary", response_model=OkResponse,
            summary="KPI cards with the change against the previous period of the same length")
def summary(service: Service, f: Filters, start: Start = None, end: End = None):
    return ok(service.summary(start, end, f))


@router.get("/dashboard/trends", response_model=OkResponse, summary="A KPI per day, week or month (get_trend)")
def trends(service: Service, f: Filters, start: Start = None, end: End = None, kpi: Kpi = "net_sales",
           granularity: Annotated[str, Query(max_length=8, description="day, week or month")] = "week"):
    return ok(service.trends(kpi, granularity, start, end, f))


@router.get("/dashboard/categories", response_model=OkResponse,
            summary="Categories ranked by a KPI, and the underperforming categories")
def categories(service: Service, f: Filters, start: Start = None, end: End = None, kpi: Kpi = "net_sales"):
    return ok(service.categories(kpi, start, end, f))


@router.get("/dashboard/products", response_model=OkResponse, summary="Products ranked by a KPI (rank)")
def products(service: Service, f: Filters, start: Start = None, end: End = None, kpi: Kpi = "net_sales",
             top_n: Annotated[int, Query(description="1 to 50")] = 10,
             order: Annotated[str, Query(max_length=4, description="desc or asc")] = "desc"):
    return ok(service.products(kpi, top_n, order, start, end, f))


@router.get("/dashboard/customers", response_model=OkResponse, summary="Customer activity and customer KPIs")
def customers(service: Service, f: Filters, start: Start = None, end: End = None):
    return ok(service.customers(start, end, f))


@router.get("/dashboard/inventory", response_model=OkResponse,
            summary="Inventory status as of the period end (below reorder, shortages, days of cover)")
def inventory(service: Service, f: Filters, start: Start = None, end: End = None):
    return ok(service.inventory(start, end, f))


@router.get("/dashboard/returns", response_model=OkResponse, summary="Refunds, returned units, defects, reasons")
def returns(service: Service, f: Filters, start: Start = None, end: End = None):
    return ok(service.returns(start, end, f))


@router.get("/dashboard/expenses", response_model=OkResponse, summary="Expenses for one calendar month")
def expenses(service: Service, month: Annotated[str | None, Query(max_length=7, description="YYYY-MM")] = None,
             end: End = None):
    return ok(service.expenses(month, end))


@router.get("/dashboard/marketing", response_model=OkResponse, summary="CTR, CPC, CAC and cohort revenue by channel")
def marketing(service: Service, start: Start = None, end: End = None):
    return ok(service.marketing(start, end))


@router.get("/dashboard/data-quality", response_model=OkResponse, summary="Validation gate, warnings and coverage")
def data_quality(service: Service, start: Start = None, end: End = None,
                 dataset: Annotated[str | None, Query(max_length=32)] = None):
    return ok(service.data_quality(dataset, start, end))
