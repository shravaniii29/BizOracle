import { api } from "../api/client.js";
import CategoryDonut, { SERIES_COLORS } from "../components/charts/CategoryDonut.jsx";
import TrendChart from "../components/charts/TrendChart.jsx";
import KpiCard from "../components/ui/KpiCard.jsx";
import { Card, CardHeader, DataTable, Dot, Legend, Note, PageHead, StateMessage } from "../components/ui/ui.jsx";
import { useAppState } from "../lib/appState.jsx";
import { cardsById, mergeSeries, readSeries } from "../lib/data.js";
import { count, monthName, percent, titleCase } from "../lib/format.js";
import { settle, useApi } from "../lib/useApi.js";
import { kpiProps } from "./common.js";
import L from "./layout.module.css";
import O from "./Overview.module.css";

const CARDS = [
  ["new_customers", "New Customers", "secondary"],
  ["active_customers", "Active Customers", "primary"],
  ["repeat_rate", "Repeat Rate", "tertiary"],
  ["revenue_per_customer", "Revenue per Customer", "secondary"],
];

export default function Customers() {
  const { meta, period, previous } = useAppState();
  const { data, loading, error, reload } = useApi(() => {
    if (!period) return null;
    return settle([
      api.customers({ start: period.start, end: period.end }),
      previous ? api.customers({ start: previous.start, end: previous.end }) : null,
    ]);
  }, [period?.key]);
  const trend = useApi(
    () =>
      Promise.all([
        api.trends({ kpi: "active_customers", granularity: "month" }),
        api.trends({ kpi: "new_customers", granularity: "month" }),
      ]),
    [],
  );

  const [now, before] = data || [];
  const cards = cardsById(now?.value?.cards);
  const prev = cardsById(before?.value?.cards);
  const activity = now?.value?.activity?.result;
  const statusCounts = activity?.status_counts || {};
  const statusItems = Object.entries(statusCounts).map(([label, value], i) => ({
    label: titleCase(label),
    value,
    color: SERIES_COLORS[i % SERIES_COLORS.length],
  }));
  const totalCustomers = statusItems.reduce((s, i) => s + (i.value || 0), 0);
  statusItems.forEach((i) => {
    i.share = totalCustomers ? i.value / totalCustomers : null;
  });
  const inactive = (activity?.results || []).find((r) => r.kpi_id === "inactive_customers");
  const inactiveRows = (inactive?.rows || []).slice(0, 10);
  const trendRows = trend.data
    ? mergeSeries({ active: readSeries(trend.data[0]), fresh: readSeries(trend.data[1]) })
    : [];
  const w = meta?.window;

  return (
    <>
      <PageHead
        title="Customer Insights"
        subtitle={period ? `${monthName(period.start, true)}${previous ? `, compared with ${monthName(previous.start, true)}` : ""}; customer status as of ${activity?.as_of || period.end}.` : ""}
      />
      <section className={L.kpis} aria-label="Customer metrics">
        {CARDS.map(([id, label, tone]) => (
          <KpiCard key={id} label={label} {...kpiProps(cards[id], { tone, loading, error: now?.error, previous: prev[id] })} />
        ))}
      </section>

      <section className={L.grid12}>
        <Card className={L.span8}>
          <CardHeader
            title="Customer Activity"
            subtitle={`Active and new customers per month${w ? `, ${monthName(w.start, true)} – ${monthName(w.end, true)}` : ""}`}
          >
            <Legend
              items={[
                { label: "Active", color: "#d3bbff" },
                { label: "New", color: "#e3c282" },
              ]}
            />
          </CardHeader>
          {trend.loading || trend.error ? (
            <StateMessage loading={trend.loading} error={trend.error} onRetry={trend.reload} minHeight={288} />
          ) : (
            <TrendChart
              data={trendRows}
              height={288}
              showYAxis
              series={[
                { key: "active", label: "Active customers", color: "#d3bbff", kind: "area", unit: "count" },
                { key: "fresh", label: "New customers", color: "#e3c282", kind: "line", unit: "count" },
              ]}
            />
          )}
        </Card>

        <Card className={L.span4}>
          <div className={O.donutHead}>
            <h2 className={O.cardTitle}>Customer Status</h2>
            <p className={O.cardSubtitle}>As of {activity?.as_of || "the period end"}</p>
          </div>
          {loading || error || !statusItems.length ? (
            <StateMessage loading={loading} error={error || now?.error} onRetry={reload} empty={!statusItems.length} />
          ) : (
            <>
              <CategoryDonut items={statusItems} centerValue={count(totalCustomers)} centerLabel="Customers" format={count} />
              <div className={O.legendList}>
                {statusItems.map((item) => (
                  <div key={item.label} className={O.legendRow}>
                    <span className={O.legendName}>
                      <Dot color={item.color} />
                      {item.label}
                    </span>
                    <span className={O.legendValue}>
                      {count(item.value)} · {percent(item.share, 0)}
                    </span>
                  </div>
                ))}
              </div>
            </>
          )}
        </Card>

        <Card className={L.span12}>
          <CardHeader
            title="Longest Inactive Customers"
            subtitle={activity ? `${count(activity.inactive_total)} inactive customers as of ${activity.as_of}` : ""}
          />
          {loading || error || !inactiveRows.length ? (
            <StateMessage
              loading={loading}
              error={error || now?.error}
              onRetry={reload}
              empty={!inactiveRows.length}
              emptyText="No inactive customers."
            />
          ) : (
            <>
              <DataTable
                caption="Inactive customers by days since their last order"
                rowKey={(r) => r.member}
                rows={inactiveRows}
                columns={[
                  { key: "member", label: "Customer", mono: true },
                  { key: "rank", label: "Rank", numeric: true },
                  { key: "value", label: "Days since last order", numeric: true, render: (r) => count(r.value) },
                ]}
              />
              <Note>Showing the first 10 by days since the last order.</Note>
            </>
          )}
        </Card>
      </section>
    </>
  );
}
