import { useState } from "react";
import { api } from "../api/client.js";
import TrendChart from "../components/charts/TrendChart.jsx";
import KpiCard from "../components/ui/KpiCard.jsx";
import { Card, CardHeader, DataTable, Legend, PageHead } from "../components/ui/ui.jsx";
import { exactByUnit, inr, percent, shortDate } from "../lib/format.js";
import { useApi } from "../lib/useApi.js";
import L from "./layout.module.css";
import S from "./ml.module.css";
import { MlState, SelectChip, StaleBanner, longDate } from "./mlShared.jsx";

// Series colours: Stitch secondary, accent and tertiary (validated for separation, plus distinct marks).
const C = { actual: "#b4c5ff", backtest: "#a879ff", forecast: "#e3c282" };
const METHOD_LABEL = { xgboost: "XGBoost", seasonal_naive: "Seasonal naive", weekday_average: "Weekday average (4 weeks)" };
const DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

function chartRows(data) {
  const rows = new Map();
  const put = (date, key, value) => {
    if (!rows.has(date)) rows.set(date, { date, label: shortDate(date) });
    rows.get(date)[key] = value;
  };
  data.history.forEach((r) => put(r.date, "actual", r.actual));
  data.backtest.forEach((r) => put(r.date, "backtest", r.predicted));
  data.forecast.forEach((r) => put(r.date, "forecast", r.predicted));
  return [...rows.values()].sort((a, b) => (a.date < b.date ? -1 : 1));
}

function r2(value) {
  return typeof value === "number" ? value.toFixed(2) : "—";
}

export default function Forecasting() {
  const [category, setCategory] = useState("");
  const [horizon, setHorizon] = useState("7");
  const { data, loading, error, reload } = useApi(
    () => api.mlForecast({ category: category || undefined, horizon, history_days: 56 }),
    [category, horizon],
  );

  if (!data && (loading || error)) {
    return (
      <>
        <PageHead title="Forecasting" subtitle="Daily net sales forecast by XGBoost, after the data cutoff." />
        <MlState loading={loading} error={error} onRetry={reload} />
      </>
    );
  }

  const xgb = data.metrics.xgboost || {};
  const total = data.forecast.reduce((sum, r) => sum + (r.predicted || 0), 0);
  const first = data.forecast[0]?.date;
  const last = data.forecast[data.forecast.length - 1]?.date;
  const scopeLabel = data.category || "all categories";
  const ranked = Object.entries(data.metrics)
    .filter(([, m]) => typeof m?.mae === "number")
    .sort((a, b) => a[1].mae - b[1].mae);
  const bestBaseline = ranked.find(([m]) => m !== "xgboost");
  const best = (key) => {
    const values = Object.values(data.metrics).map((m) => m?.[key]).filter((v) => typeof v === "number");
    if (!values.length) return null;
    return key === "r2" ? Math.max(...values) : Math.min(...values);
  };
  const cell = (method, key, fmt) => {
    const v = data.metrics[method]?.[key];
    return <span className={v !== null && v === best(key) ? S.best : undefined}>{fmt(v)}</span>;
  };

  return (
    <>
      <PageHead
        title="Forecasting"
        subtitle={`Daily net sales for ${scopeLabel}, predicted by XGBoost for the ${data.horizon} day${data.horizon === 1 ? "" : "s"} after the data cutoff.`}
      />
      <StaleBanner data={data.data} />

      <div className={S.filters}>
        <SelectChip
          label="Scope"
          icon="category"
          value={category}
          onChange={setCategory}
          options={[{ value: "", label: "All categories" }, ...data.categories.map((c) => ({ value: c, label: c }))]}
        />
        <SelectChip
          label="Horizon"
          icon="date_range"
          value={horizon}
          onChange={setHorizon}
          options={Array.from({ length: data.max_horizon }, (_, i) => ({
            value: String(i + 1),
            label: `${i + 1} day${i ? "s" : ""}`,
          }))}
        />
      </div>

      <section className={L.kpis} aria-label="Forecast summary">
        <KpiCard
          label="Forecast Net Sales"
          value={inr(total)}
          title={exactByUnit(total, "₹")}
          footnote={first ? `${longDate(first)} – ${longDate(last)}, after the data cutoff` : null}
        />
        <KpiCard
          label="Backtest MAE (XGBoost)"
          value={inr(xgb.mae)}
          title={exactByUnit(xgb.mae, "₹")}
          footnote={`Average daily error over 8 weekly folds · WAPE ${percent(xgb.wape)}`}
        />
        <KpiCard
          label="Lowest Backtest Error"
          textValue
          value={METHOD_LABEL[data.best_method] || "—"}
          footnote="Lowest MAE of the three methods for this scope"
        />
        <KpiCard
          label="Backtest R²"
          value={r2(xgb.r2)}
          footnote={data.scope === "business_total" ? "Business total per day" : `${data.category}, per day`}
        />
      </section>

      <section className={L.grid12}>
        <Card className={L.span12}>
          <CardHeader
            title="Actual vs Predicted Net Sales"
            subtitle="Actuals before the cutoff, rolling-origin backtest predictions, and the forecast after the cutoff"
          >
            <Legend
              items={[
                { label: "Actual", color: C.actual },
                { label: "Backtest prediction", color: C.backtest },
                { label: "Forecast", color: C.forecast },
              ]}
            />
          </CardHeader>
          <TrendChart
            data={chartRows(data)}
            height={300}
            showYAxis
            marker={{ x: shortDate(data.data.cutoff), label: "Data cutoff" }}
            series={[
              { key: "actual", label: "Actual", color: C.actual, kind: "area", unit: "₹" },
              { key: "backtest", label: "Backtest prediction", color: C.backtest, kind: "line", unit: "₹" },
              { key: "forecast", label: "Forecast", color: C.forecast, kind: "line", unit: "₹", dashed: true },
            ]}
          />
        </Card>

        <Card className={L.span5}>
          <CardHeader title="Forecast" subtitle={`Predicted net sales for ${scopeLabel}`} />
          <DataTable
            caption="Forecast per day"
            rowKey={(r) => r.date}
            rows={data.forecast}
            columns={[
              { key: "date", label: "Date", render: (r) => longDate(r.date) },
              { key: "day", label: "Day", render: (r) => DAYS[new Date(`${r.date}T00:00:00Z`).getUTCDay()] },
              {
                key: "predicted",
                label: "Net sales",
                numeric: true,
                render: (r) => <span title={exactByUnit(r.predicted, "₹")}>{inr(r.predicted)}</span>,
              },
            ]}
          />
        </Card>

        <Card className={L.span7}>
          <CardHeader
            title="Backtest Comparison"
            subtitle={`Rolling-origin backtest, ${longDate(data.backtest_blocks[0][0])} – ${longDate(data.backtest_blocks[data.backtest_blocks.length - 1][1])}`}
          />
          <DataTable
            caption="Backtest metrics by method"
            rowKey={(r) => r}
            rows={["xgboost", "seasonal_naive", "weekday_average"]}
            columns={[
              { key: "method", label: "Method", render: (m) => <span className={S.methodName}>{METHOD_LABEL[m]}</span> },
              { key: "mae", label: "MAE", numeric: true, render: (m) => cell(m, "mae", inr) },
              { key: "rmse", label: "RMSE", numeric: true, render: (m) => cell(m, "rmse", inr) },
              { key: "r2", label: "R²", numeric: true, render: (m) => cell(m, "r2", r2) },
              { key: "wape", label: "WAPE", numeric: true, render: (m) => cell(m, "wape", (v) => percent(v)) },
            ]}
          />
          <p className={S.verdict}>
            {data.xgboost_beats_baselines
              ? `In the backtest, XGBoost had the lowest MAE for ${scopeLabel} (${inr(xgb.mae)} against ${inr(bestBaseline?.[1]?.mae)} for the ${METHOD_LABEL[bestBaseline?.[0]]?.toLowerCase()} baseline).`
              : `In the backtest, XGBoost did not beat the ${METHOD_LABEL[data.best_method]?.toLowerCase()} baseline for ${scopeLabel}. Read the forecast with that in mind.`}
          </p>
        </Card>

        <Card className={L.span12}>
          <CardHeader title="Model" subtitle="Training and version information" />
          <div className={S.facts}>
            <div className={S.fact}>
              <span className={S.factLabel}>Version</span>
              <span className={`${S.factValue} ${S.mono}`}>{data.model.version}</span>
            </div>
            <div className={S.fact}>
              <span className={S.factLabel}>Trained</span>
              <span className={S.factValue}>{data.model.trained_at.replace("T", " ").slice(0, 16)} UTC</span>
            </div>
            <div className={S.fact}>
              <span className={S.factLabel}>Training window</span>
              <span className={S.factValue}>
                {longDate(data.model.training_window[0])} – {longDate(data.model.training_window[1])} ·{" "}
                {data.model.training_rows.toLocaleString("en-IN")} category-days
              </span>
            </div>
            <div className={S.fact}>
              <span className={S.factLabel}>Target and granularity</span>
              <span className={S.factValue}>Net sales (₹) per category per day, summed for all categories</span>
            </div>
            <div className={S.fact}>
              <span className={S.factLabel}>Features</span>
              <span className={S.factValue}>
                {data.model.features} (calendar, category, sales from 7–28 days earlier, rolling averages, lagged price
                and discount rate)
              </span>
            </div>
            <div className={S.fact}>
              <span className={S.factLabel}>Parameters</span>
              <span className={`${S.factValue} ${S.mono}`}>
                depth {data.model.params.max_depth} · eta {data.model.params.eta} · {data.model.params.num_boost_round}{" "}
                trees
              </span>
            </div>
          </div>
          <div className={S.notes}>
            {data.notes.map((n) => (
              <span key={n}>• {n.charAt(0).toUpperCase() + n.slice(1)}</span>
            ))}
          </div>
        </Card>
      </section>
    </>
  );
}
