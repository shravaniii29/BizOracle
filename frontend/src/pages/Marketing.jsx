import { api } from "../api/client.js";
import TrendChart from "../components/charts/TrendChart.jsx";
import KpiCard from "../components/ui/KpiCard.jsx";
import { Card, CardHeader, DataTable, Note, PageHead, ShareBars, StateMessage } from "../components/ui/ui.jsx";
import { useAppState } from "../lib/appState.jsx";
import { readSeries } from "../lib/data.js";
import { byUnit, exactByUnit, inr, monthName, titleCase } from "../lib/format.js";
import { settle, useApi } from "../lib/useApi.js";
import { kpiProps } from "./common.js";
import L from "./layout.module.css";

const METRICS = [
  ["ctr", "Click-through Rate", "secondary"],
  ["cpc", "Cost per Click", "tertiary"],
  ["attributed_cac", "Attributed CAC", "primary"],
  ["cohort_revenue_30d", "30-day Cohort Revenue", "secondary"],
];

/** A channel metric (a _brief of a KPI result) as a card-like object. */
const asCard = (brief) =>
  brief ? { available: true, value: brief.value, unit: brief.unit, status: brief.status, reason: brief.reason } : null;

const cell = (brief) =>
  brief?.value === null || brief?.value === undefined ? (
    <span style={{ color: "var(--on-surface-variant)" }}>—</span>
  ) : (
    <span title={exactByUnit(brief.value, brief.unit)}>{byUnit(brief.value, brief.unit)}</span>
  );

export default function Marketing() {
  const { meta, period, previous } = useAppState();
  const { data, loading, error, reload } = useApi(() => {
    if (!period) return null;
    return settle([
      api.marketing({ start: period.start, end: period.end }),
      previous ? api.marketing({ start: previous.start, end: previous.end }) : null,
    ]);
  }, [period?.key]);
  const spend = useApi(() => api.trends({ kpi: "marketing_spend", granularity: "month" }), []);

  const [now, before] = data || [];
  const result = now?.value?.result;
  const channels = result?.channels || [];
  const overall = channels.find((c) => c.channel === "all");
  const overallPrev = (before?.value?.result?.channels || []).find((c) => c.channel === "all");
  const perChannel = channels.filter((c) => c.channel !== "all");
  const cacItems = perChannel
    .filter((c) => typeof c.attributed_cac?.value === "number")
    .map((c) => ({ label: titleCase(c.channel), value: c.attributed_cac.value }));
  const maxCac = Math.max(...cacItems.map((i) => i.value), 0);
  const w = meta?.window;

  return (
    <>
      <PageHead
        title="Marketing"
        subtitle={period ? `${monthName(period.start, true)}${previous ? `, compared with ${monthName(previous.start, true)}` : ""}. Acquisition-channel attribution.` : ""}
      />
      <section className={L.kpis} aria-label="Marketing metrics">
        {METRICS.map(([id, label, tone]) => (
          <KpiCard
            key={id}
            label={label}
            {...kpiProps(asCard(overall?.[id]) || (now ? { available: false, message: "Not available" } : null), {
              tone,
              loading,
              error: now?.error,
              previous: asCard(overallPrev?.[id]),
            })}
          />
        ))}
      </section>

      <section className={L.grid12}>
        <Card className={L.span8}>
          <CardHeader title="Channel Efficiency" subtitle={period ? `Per marketing channel, ${monthName(period.start, true)}` : ""} />
          {loading || error || !perChannel.length ? (
            <StateMessage loading={loading} error={error || now?.error} onRetry={reload} empty={!perChannel.length} />
          ) : (
            <>
              <DataTable
                caption="Marketing efficiency by channel"
                rowKey={(r) => r.channel}
                rows={perChannel}
                columns={[
                  { key: "channel", label: "Channel", render: (r) => titleCase(r.channel) },
                  { key: "ctr", label: "CTR", numeric: true, render: (r) => cell(r.ctr) },
                  { key: "cpc", label: "CPC", numeric: true, render: (r) => cell(r.cpc) },
                  { key: "attributed_cac", label: "Attributed CAC", numeric: true, render: (r) => cell(r.attributed_cac) },
                  { key: "cohort_revenue_30d", label: "30-day cohort revenue", numeric: true, render: (r) => cell(r.cohort_revenue_30d) },
                ]}
              />
              {result?.note ? <Note>{result.note}</Note> : null}
            </>
          )}
        </Card>

        <Card className={L.span4}>
          <CardHeader title="Attributed CAC by Channel" subtitle="Spend per attributed new customer (lower is better)" />
          {loading || error || !cacItems.length ? (
            <StateMessage
              loading={loading}
              error={error || now?.error}
              onRetry={reload}
              empty={!cacItems.length}
              emptyText="No channel has attributed new customers in this period."
            />
          ) : (
            <ShareBars
              color="var(--primary)"
              items={cacItems.map((i) => ({ label: i.label, fraction: maxCac ? i.value / maxCac : 0, valueText: inr(i.value) }))}
            />
          )}
        </Card>

        <Card className={L.span12}>
          <CardHeader
            title="Marketing Spend"
            subtitle={`Spend per month${w ? `, ${monthName(w.start, true)} – ${monthName(w.end, true)}` : ""}`}
          />
          {spend.loading || spend.error ? (
            <StateMessage loading={spend.loading} error={spend.error} onRetry={spend.reload} minHeight={240} />
          ) : (
            <TrendChart
              data={readSeries(spend.data)}
              height={240}
              showYAxis
              series={[{ key: "value", label: "Marketing spend", color: "#a879ff", kind: "area", unit: "₹" }]}
            />
          )}
        </Card>
      </section>
    </>
  );
}
