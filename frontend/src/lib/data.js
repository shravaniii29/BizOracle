// Reading the S1 payloads. The API returns the analytics tool envelopes unchanged:
// {ok, tool, tool_id, request, result, result_ids, data_fingerprint}; `result` is the catalogue result object.

import { bucketLabel, count, inr, percent, titleCase } from "./format.js";

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

/** A summary/customer/inventory card: {kpi_id, available, data: envelope, comparison?} or {available: false, reason, message}. */
export function readCard(card) {
  if (!card) return { available: false, message: "Not loaded" };
  if (!card.available) return { available: false, kpiId: card.kpi_id, reason: card.reason, message: card.message };
  const r = card.data?.result || {};
  return {
    available: true,
    kpiId: card.kpi_id,
    name: r.name,
    unit: r.unit,
    value: r.value,
    status: r.status,
    reason: r.reason,
    resultId: r.result_id,
    comparison: readComparison(card.comparison),
  };
}

/** compare_periods inside a card: percent change for money/counts, change in points for rates. */
export function readComparison(comparison) {
  if (!comparison?.available) return null;
  const r = comparison.data?.result;
  if (!r) return null;
  return {
    change: r.change,
    percent: r.percent_change_status === "ok" ? r.percent_change : null,
    unit: r.unit,
    isRate: r.unit === "fraction",
  };
}

export function cardsById(cards) {
  const out = {};
  for (const card of cards || []) out[card.kpi_id] = readCard(card);
  return out;
}

/** A get_kpi envelope (from /api/kpis/{id}). */
export function readKpi(envelope) {
  const r = envelope?.result;
  if (!r) return { available: false };
  return { available: true, value: r.value, unit: r.unit, status: r.status, reason: r.reason, name: r.name, details: r.details };
}

/** get_trend envelope → chart rows. Undefined buckets stay null (a gap), never zero. */
export function readSeries(envelope) {
  const r = envelope?.result;
  if (!r?.points) return [];
  return r.points.map((p) => ({
    key: p.period?.label ?? p.period?.start,
    label: bucketLabel(p.period, r.granularity),
    start: p.period?.start,
    end: p.period?.end,
    complete: p.period?.complete !== false,
    value: isNum(p.value) ? p.value : null,
    status: p.status,
  }));
}

/** Merge several series by bucket key: [{label, a: v1, b: v2}, …]. */
export function mergeSeries(seriesByKey) {
  const rows = new Map();
  for (const [name, series] of Object.entries(seriesByKey)) {
    for (const point of series || []) {
      if (!rows.has(point.key)) rows.set(point.key, { key: point.key, label: point.label, complete: point.complete });
      const row = rows.get(point.key);
      row[name] = point.value;
      row.complete = row.complete && point.complete;
    }
  }
  return [...rows.values()];
}

export function rankingRows(envelope) {
  return envelope?.result?.rows || [];
}

/** Percent change of b over a (growth rule: undefined when a is 0 or missing). */
export function growth(b, a) {
  if (!isNum(a) || !isNum(b) || a === 0) return null;
  return (b - a) / Math.abs(a);
}

// ---------- Business intelligence alerts (real signals from existing endpoints) ----------

const REASON_TEXT = {
  below_reorder: "below reorder point",
  days_of_cover_below_7: "under 7 days of cover",
  stockout_last_7_days: "a stockout in the last 7 days",
};

export function buildAlerts({ categories, inventory, expenses }) {
  const alerts = [];

  // 1. Underperforming categories (§8 tests, as of the data end)
  {
    const result = categories?.underperforming?.result;
    const rows = result?.rows || [];
    const flagged = rows.filter((r) => r.status === "underperforming");
    const names = flagged.map((r) => titleCase(r.member));
    const tests = [...new Set(flagged.flatMap((r) => r.failed_tests || []))].map((t) =>
      t === "return_rate" ? "return-rate" : t,
    );
    alerts.push({
      id: "categories",
      title: "Underperforming Categories",
      tone: "error",
      count: flagged.length,
      loaded: Boolean(result),
      description: flagged.length
        ? `${names.join(", ")} failed the ${tests.join(" and ")} test${tests.length > 1 ? "s" : ""} for the latest complete months.`
        : "No category fails the growth or return-rate tests for the latest complete months.",
      metric: result ? `${flagged.length} of ${rows.length} categories` : "—",
      question: "Which categories are underperforming, and why?",
    });
  }

  // 2. Inventory shortage list (as of the period end)
  {
    const results = inventory?.status?.result?.results || [];
    const shortage = results.find((r) => r.kpi_id === "shortage_list");
    const asOf = inventory?.status?.result?.as_of;
    const total = shortage?.members_total ?? 0;
    const first = shortage?.rows?.[0];
    const reasons = shortage
      ? Object.keys(REASON_TEXT).filter((k) => (shortage.rows || []).some((r) => (r.reasons || []).includes(k)))
      : [];
    alerts.push({
      id: "inventory",
      title: "Inventory Shortage Risk",
      tone: "tertiary",
      count: total,
      loaded: Boolean(shortage),
      description: total
        ? `${count(total)} product${total === 1 ? "" : "s"} with ${reasons.map((k) => REASON_TEXT[k]).join(", ")} as of ${asOf}.`
        : `No product is below its reorder point or short of cover as of ${asOf || "the period end"}.`,
      metric: first
        ? `${first.member}: ${first.value === null || first.value === undefined ? "no recent demand" : `${first.value.toFixed(1)} days cover`}`
        : "—",
      question: `Which products are on the shortage list as of ${asOf || "the end of the period"}?`,
    });
  }

  // 3. Rising expenses (month over month)
  {
    const results = expenses?.changes?.result?.results || [];
    const rising = results.find((r) => r.kpi_id === "rising_expenses");
    const rows = rising?.rows || [];
    const top = rows[0];
    const noBase = rising?.status === "incomplete_period";
    alerts.push({
      id: "expenses",
      title: "Rising Expenses",
      tone: "secondary",
      count: rows.length,
      loaded: Boolean(rising),
      description: noBase
        ? "The first month of the data has no previous month to compare."
        : rows.length
          ? `${rows.map((r) => titleCase(r.member)).join(", ")} rose month over month by at least ${percent(rising.details?.min_fraction, 0)} and ${inr(rising.details?.min_amount)}.`
          : "No expense category rose beyond the month-over-month thresholds.",
      metric: top ? `+${inr(top.mom_change)} ${titleCase(top.member)}` : "—",
      question: `Which expenses rose in ${expenses?.month || "the latest month"} compared with the month before?`,
    });
  }

  return alerts;
}
