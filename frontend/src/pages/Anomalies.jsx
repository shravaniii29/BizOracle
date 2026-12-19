import { useEffect, useState } from "react";
import { api } from "../api/client.js";
import TrendChart from "../components/charts/TrendChart.jsx";
import Icon from "../components/ui/Icon.jsx";
import KpiCard from "../components/ui/KpiCard.jsx";
import { DataTable, PageHead, Pill, Segmented, StateMessage } from "../components/ui/ui.jsx";
import { useAppState } from "../lib/appState.jsx";
import { count, inr, monthName, shortDate, titleCase } from "../lib/format.js";
import { useRouter } from "../lib/router.jsx";
import { useApi } from "../lib/useApi.js";
import L from "./layout.module.css";
import S from "./ml.module.css";
import { Disclaimer, MlState, SelectChip, StaleBanner, longDate } from "./mlShared.jsx";

const PAGE = 50;
const TONE = { high: "error", medium: "tertiary", low: "secondary" };
const ENTITY_LABEL = { business: "Business-day", category: "Category-day", product: "Product-day" };

/** Values by the unit the model reported: ₹, count, fraction (share) or ratio (×). */
function fmt(value, unit) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (unit === "₹") return inr(value);
  if (unit === "fraction") return `${(value * 100).toFixed(1)}%`;
  if (unit === "ratio") return `${value.toFixed(2)}×`;
  return Number.isInteger(value) ? count(value) : value.toFixed(1);
}

function entityTitle(item) {
  if (item.entity_type === "business") return "Whole business";
  if (item.entity_type === "category") return `Category: ${item.entity_id}`;
  return `Product ${item.entity_id}${item.category ? ` · ${item.category}` : ""}`;
}

function question(item) {
  const who = item.entity_type === "business" ? "the business" : item.entity_type === "category"
    ? `the ${item.entity_id} category` : `product ${item.entity_id}`;
  return `What happened to ${who} around ${item.date}? Look at ${(item.metric_label || "its sales").toLowerCase()} that week.`;
}

function Detail({ id }) {
  const { data, loading, error, reload } = useApi(() => api.mlAnomaly(id), [id]);
  if (loading || error) return <StateMessage loading={loading} error={error} onRetry={reload} />;
  const unit = data.unit;
  const rows = (data.context || []).map((p) => ({ label: shortDate(p.date), observed: p.observed, reference: p.reference }));
  return (
    <div className={S.detail}>
      {rows.length ? (
        <div>
          <div className={S.detailTitle}>
            {data.metric_label}: 14 days before to 7 days after ({data.reference_kind})
          </div>
          <TrendChart
            data={rows}
            height={200}
            showYAxis
            marker={{ x: shortDate(data.date), label: "Flagged" }}
            series={[
              { key: "observed", label: "Observed", color: "#b4c5ff", kind: "area", unit },
              { key: "reference", label: "Usual (reference)", color: "#e3c282", kind: "line", unit, dashed: true },
            ]}
          />
        </div>
      ) : null}
      <div>
        <div className={S.detailTitle}>Deviations behind the flag (|robust z| ≥ 3)</div>
        <DataTable
          caption="Feature deviations"
          rowKey={(d) => d.metric}
          rows={data.deviations}
          columns={[
            { key: "label", label: "Metric", render: (d) => d.label },
            { key: "observed", label: "Observed", numeric: true, render: (d) => fmt(d.observed, d.unit) },
            { key: "reference", label: "Usual", numeric: true, render: (d) => (d.reference === null ? "No reference" : fmt(d.reference, d.unit)) },
            { key: "z", label: "Robust z", numeric: true, render: (d) => `${d.z > 0 ? "+" : ""}${d.z.toFixed(1)}` },
          ]}
        />
      </div>
      <p className={S.itemText}>
        Isolation Forest score {data.score.toFixed(3)}, in the top{" "}
        {Math.max(0.01, (1 - data.score_percentile) * 100).toFixed(2)}% of {count(data.model_summary.rows_scored)} scored{" "}
        {data.entity_type}-days. {data.disclaimer}
      </p>
    </div>
  );
}

function Item({ item }) {
  const [open, setOpen] = useState(false);
  const { navigate } = useRouter();
  return (
    <article className={`${S.item} ${open ? S.itemOpen : ""}`}>
      <div className={S.itemHead}>
        <div>
          <h3 className={S.itemTitle}>{entityTitle(item)}</h3>
          <div className={S.itemMeta}>
            <span>{longDate(item.date)}</span>
            <span>{ENTITY_LABEL[item.entity_type]}</span>
            <span className={S.mono}>max |z| {item.max_abs_z.toFixed(1)}</span>
            <span className={S.mono}>top {Math.max(0.01, (1 - item.score_percentile) * 100).toFixed(2)}% score</span>
          </div>
        </div>
        <Pill badge tone={TONE[item.severity]}>{titleCase(item.severity)}</Pill>
      </div>
      <p className={S.itemText}>{item.explanation}</p>
      <div className={S.itemFoot}>
        <span className={S.metricLine}>
          {item.metric_label}: {fmt(item.observed, item.unit)}
          {item.reference !== null ? ` vs usual ${fmt(item.reference, item.unit)}` : ""}
        </span>
        <div className={S.actions}>
          <button type="button" className={S.link} onClick={() => setOpen((v) => !v)} aria-expanded={open}>
            <Icon name={open ? "expand_less" : "expand_more"} size="1rem" />
            {open ? "Hide details" : "Details"}
          </button>
          <button
            type="button"
            className={S.link}
            onClick={() => navigate(`/app/analyst?q=${encodeURIComponent(question(item))}`)}
          >
            Investigate <span aria-hidden="true">→</span>
          </button>
        </div>
      </div>
      {open ? <Detail id={item.id} /> : null}
    </article>
  );
}

export default function Anomalies() {
  const { period } = useAppState();
  const [scope, setScope] = useState("month");
  const [entity, setEntity] = useState("");
  const [severity, setSeverity] = useState("");
  const [category, setCategory] = useState("");
  const [pages, setPages] = useState(1);

  const range = scope === "month" && period ? { start: period.start, end: period.end } : {};
  useEffect(() => setPages(1), [scope, entity, severity, category, period?.key]);

  const { data, loading, error, reload } = useApi(() => {
    if (scope === "month" && !period) return null;
    return api.mlAnomalies({
      ...range,
      entity_type: entity || undefined,
      severity: severity || undefined,
      category: category || undefined,
      limit: Math.min(PAGE * pages, 500),
    });
  }, [scope, entity, severity, category, pages, period?.key]);

  const head = (
    <PageHead
      title="Anomaly Detection"
      subtitle="Unusual business-day, category-day and product-day patterns found by Isolation Forest models."
    />
  );
  if (!data && (loading || error)) {
    return (
      <>
        {head}
        <MlState loading={loading} error={error} onRetry={reload} />
      </>
    );
  }

  const counts = data.counts.by_severity;
  const scopeText = scope === "month" && period ? monthName(period.start, true) : "the whole data window";

  return (
    <>
      {head}
      <StaleBanner
        data={data.data}
        text={`The data covers ${longDate(data.data.window[0])} – ${longDate(data.data.window[1])} and ends ${data.data.days_since_cutoff} days before today. These anomalies describe that historical period, not current business performance.`}
      />
      <Disclaimer title="Statistical signals, not confirmed problems">{data.disclaimer}</Disclaimer>

      <div className={S.filters}>
        <Segmented
          label="Period"
          value={scope}
          onChange={setScope}
          options={[
            { value: "month", label: period ? monthName(period.start, true) : "Month" },
            { value: "all", label: "Whole window" },
          ]}
        />
        <Segmented
          label="Severity"
          value={severity}
          onChange={setSeverity}
          options={[
            { value: "", label: "All" },
            { value: "high", label: "High" },
            { value: "medium", label: "Medium" },
            { value: "low", label: "Low" },
          ]}
        />
        <SelectChip
          label="Level"
          icon="layers"
          value={entity}
          onChange={setEntity}
          options={[
            { value: "", label: "All levels" },
            { value: "business", label: "Business-day" },
            { value: "category", label: "Category-day" },
            { value: "product", label: "Product-day" },
          ]}
        />
        <SelectChip
          label="Category"
          icon="category"
          value={category}
          onChange={setCategory}
          options={[{ value: "", label: "All categories" }, ...data.categories.map((c) => ({ value: c, label: c }))]}
        />
      </div>

      <section className={L.kpis} aria-label="Anomaly counts">
        <KpiCard label="Anomalies" value={count(counts.high + counts.medium + counts.low)} footnote={`In ${scopeText}`} />
        <KpiCard label="High (|z| ≥ 5)" value={count(counts.high)} footnote="Strong statistical deviation" />
        <KpiCard label="Medium (|z| ≥ 4)" value={count(counts.medium)} footnote="Clear statistical deviation" />
        <KpiCard label="Low (|z| ≥ 3)" value={count(counts.low)} footnote="Moderate statistical deviation" />
      </section>

      <section className={S.list} aria-live="polite">
        {data.items.length ? (
          data.items.map((item) => <Item key={item.id} item={item} />)
        ) : (
          <div className={S.item}>
            <StateMessage
              empty
              emptyText={`No anomalies match these filters in ${scopeText}. That means no row passed both the score cut-off and the |z| ≥ 3 evidence rule.`}
            />
          </div>
        )}
        {data.total > data.items.length && data.items.length < 500 ? (
          <button type="button" className={S.more} onClick={() => setPages((p) => p + 1)} disabled={loading}>
            {loading ? "Loading…" : `Show more (${data.items.length} of ${count(data.total)})`}
          </button>
        ) : null}
      </section>
    </>
  );
}
