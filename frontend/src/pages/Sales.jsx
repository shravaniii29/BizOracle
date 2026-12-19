import { useState } from "react";
import { api } from "../api/client.js";
import TrendChart from "../components/charts/TrendChart.jsx";
import KpiCard from "../components/ui/KpiCard.jsx";
import { Card, CardFooter, CardHeader, DataTable, Legend, PageHead, Segmented, ShareBars, StateMessage } from "../components/ui/ui.jsx";
import { useAppState } from "../lib/appState.jsx";
import { cardsById, mergeSeries, rankingRows, readSeries } from "../lib/data.js";
import { byUnit, count, exactByUnit, inr, monthName, percent, titleCase } from "../lib/format.js";
import { settle, useApi } from "../lib/useApi.js";
import { kpiProps } from "./common.js";
import L from "./layout.module.css";

const CARDS = [
  ["net_sales", "Net Sales", "secondary"],
  ["net_realised_revenue", "Net Realised Revenue", "primary"],
  ["aov", "Average Order Value", "tertiary"],
  ["units", "Units Sold", "secondary"],
  ["gross_margin", "Gross Margin", "primary"],
  ["refund_ratio", "Refund Ratio", "tertiary"],
];

function SummaryCards({ period, previous }) {
  const { data, loading } = useApi(() => {
    if (!period) return null;
    return settle([
      api.summary({ start: period.start, end: period.end }),
      previous ? api.summary({ start: previous.start, end: previous.end }) : null,
    ]);
  }, [period?.key]);
  const [now, before] = data || [];
  const cards = cardsById(now?.value?.cards);
  const prev = cardsById(before?.value?.cards);
  return (
    <section className={`${L.kpis} ${L.kpis3}`} aria-label="Sales metrics">
      {CARDS.map(([id, label, tone]) => (
        <KpiCard key={id} label={label} {...kpiProps(cards[id], { tone, loading, error: now?.error, previous: prev[id] })} />
      ))}
    </section>
  );
}

function SalesTrend({ meta }) {
  const [granularity, setGranularity] = useState("week");
  const { data, loading, error, reload } = useApi(
    () =>
      Promise.all([
        api.trends({ kpi: "net_sales", granularity }),
        api.trends({ kpi: "net_realised_revenue", granularity }),
      ]),
    [granularity],
  );
  const rows = data ? mergeSeries({ sales: readSeries(data[0]), realised: readSeries(data[1]) }) : [];
  const series = [
    { key: "sales", label: "Net sales", color: "#b4c5ff", kind: "area", unit: "₹" },
    { key: "realised", label: "Net realised revenue", color: "#d3bbff", kind: "line", unit: "₹" },
  ];
  const w = meta?.window;
  return (
    <Card className={L.span12}>
      <CardHeader
        title="Revenue Trend"
        subtitle={`Net sales and net realised revenue (after refunds)${w ? `, ${monthName(w.start, true)} – ${monthName(w.end, true)}` : ""}. Partial buckets are marked in the tooltip.`}
      >
        <Legend
          items={[
            { label: "Net sales", color: "#b4c5ff" },
            { label: "Net realised revenue", color: "#d3bbff" },
          ]}
        />
        <Segmented
          label="Granularity"
          value={granularity}
          onChange={setGranularity}
          options={[
            { value: "day", label: "Daily" },
            { value: "week", label: "Weekly" },
            { value: "month", label: "Monthly" },
          ]}
        />
      </CardHeader>
      {loading || error ? (
        <StateMessage loading={loading} error={error} onRetry={reload} minHeight={288} />
      ) : (
        <TrendChart data={rows} series={series} height={288} showYAxis />
      )}
    </Card>
  );
}

function Products({ period }) {
  const [order, setOrder] = useState("desc");
  const { data, loading, error, reload } = useApi(
    () => (period ? api.products({ kpi: "net_sales", top_n: 10, order, start: period.start, end: period.end }) : null),
    [period?.key, order],
  );
  const rows = rankingRows(data);
  return (
    <Card className={L.span7}>
      <CardHeader title="Products by Net Sales" subtitle={period ? monthName(period.start, true) : ""}>
        <Segmented
          label="Order"
          value={order}
          onChange={setOrder}
          options={[
            { value: "desc", label: "Top 10" },
            { value: "asc", label: "Bottom 10" },
          ]}
        />
      </CardHeader>
      {loading || error || !rows.length ? (
        <StateMessage loading={loading} error={error} empty={!rows.length} onRetry={reload} />
      ) : (
        <DataTable
          caption="Products ranked by net sales"
          rowKey={(r) => r.member}
          rows={rows}
          columns={[
            { key: "member", label: "Product", mono: true },
            { key: "rank", label: "Rank", numeric: true },
            { key: "value", label: "Net sales", numeric: true, render: (r) => <span title={exactByUnit(r.value, "₹")}>{inr(r.value)}</span> },
            { key: "share", label: "Share", numeric: true, render: (r) => percent(r.share) },
          ]}
        />
      )}
    </Card>
  );
}

function Expenses({ period }) {
  const { data, loading, error, reload } = useApi(() => (period ? api.expenses({ month: period.key }) : null), [period?.key]);
  const cards = cardsById(data?.cards);
  const opex = cards.opex;
  const byCategory = data?.cards?.find((c) => c.kpi_id === "expense_by_category");
  const rows = byCategory?.available ? byCategory.data?.result?.rows || [] : [];
  return (
    <Card className={L.span5}>
      <CardHeader title="Operating Expenses" subtitle={period ? monthName(period.start, true) : ""} />
      {loading || error ? (
        <StateMessage loading={loading} error={error} onRetry={reload} />
      ) : (
        <>
          {rows.length ? (
            <ShareBars
              color="var(--tertiary)"
              items={rows.map((r) => ({ label: titleCase(r.member), fraction: r.share, valueText: inr(r.value) }))}
            />
          ) : (
            <StateMessage empty emptyText="No expenses recorded for this month." />
          )}
          <CardFooter className={L.spacer}>
            <span>Total operating expenses</span>
            <span title={exactByUnit(opex?.value, "₹")} style={{ color: "var(--on-surface)", fontWeight: 600 }}>
              {opex?.available ? inr(opex.value) : "—"}
            </span>
          </CardFooter>
        </>
      )}
    </Card>
  );
}

function Returns({ period }) {
  const { data, loading, error, reload } = useApi(
    () => (period ? api.returns({ start: period.start, end: period.end }) : null),
    [period?.key],
  );
  const cards = cardsById(data?.cards);
  const mix = data?.cards?.find((c) => c.kpi_id === "return_reason_mix");
  const reasons = mix?.available ? mix.data?.result?.rows || [] : [];
  const stat = (id, label) => (
    <div className={L.stat}>
      <div className={L.statLabel}>{label}</div>
      <div className={L.statValue} title={exactByUnit(cards[id]?.value, cards[id]?.unit)}>
        {cards[id]?.available ? byUnit(cards[id].value, cards[id].unit) : "—"}
      </div>
    </div>
  );
  return (
    <Card className={L.span12}>
      <CardHeader title="Returns" subtitle={`Refunds, returned units and return reasons${period ? `, ${monthName(period.start, true)}` : ""}`} />
      {loading || error ? (
        <StateMessage loading={loading} error={error} onRetry={reload} />
      ) : (
        <>
          <div className={L.stats}>
            {stat("refund_ratio", "Refund ratio")}
            {stat("returned_units", "Returned units")}
            {stat("defective_rate", "Defective rate")}
          </div>
          <div className={L.subhead}>Return reasons</div>
          {reasons.length ? (
            <ShareBars
              color="var(--primary)"
              items={reasons.map((r) => ({
                label: titleCase(r.member),
                fraction: r.share,
                valueText: `${count(r.value)} · ${percent(r.share)}`,
              }))}
            />
          ) : (
            <StateMessage empty emptyText="No returns in this period." />
          )}
        </>
      )}
    </Card>
  );
}

export default function Sales() {
  const { meta, period, previous } = useAppState();
  return (
    <>
      <PageHead
        title="Sales & Revenue"
        subtitle={period ? `${monthName(period.start, true)}${previous ? `, compared with ${monthName(previous.start, true)}` : ""}.` : ""}
      />
      <SummaryCards period={period} previous={previous} />
      <section className={L.grid12}>
        <SalesTrend meta={meta} />
        <Products period={period} />
        <Expenses period={period} />
        <Returns period={period} />
      </section>
    </>
  );
}
