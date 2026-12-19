// Display formatting only. Values arrive from the API exactly as the analytics tools computed them
// (money to the paisa, rates as fractions, counts as integers); nothing here changes a value.

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const grouping = new Intl.NumberFormat("en-IN");
const money2 = new Intl.NumberFormat("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

/** ₹ in Indian units: crore (Cr) and lakh (L) above one lakh, grouped rupees below. */
export function inr(value, { compact = true } = {}) {
  if (!isNum(value)) return "—";
  const sign = value < 0 ? "−" : "";
  const abs = Math.abs(value);
  if (compact && abs >= 1e7) return `${sign}₹${(abs / 1e7).toFixed(2)} Cr`;
  if (compact && abs >= 1e5) return `${sign}₹${(abs / 1e5).toFixed(2)} L`;
  if (compact) return `${sign}₹${grouping.format(Math.round(abs))}`;
  return `${sign}₹${money2.format(abs)}`;
}

export const inrExact = (value) => inr(value, { compact: false });

export function count(value) {
  return isNum(value) ? grouping.format(Math.round(value)) : "—";
}

export function percent(fraction, digits = 1) {
  return isNum(fraction) ? `${(fraction * 100).toFixed(digits)}%` : "—";
}

export function days(value) {
  if (!isNum(value)) return "—";
  return Number.isInteger(value) ? `${value} days` : `${value.toFixed(1)} days`;
}

/** Format by catalogue unit: "₹", "count", "fraction"/"fractions", "ratio", "days". */
export function byUnit(value, unit, opts) {
  switch (unit) {
    case "₹":
      return inr(value, opts);
    case "count":
      return count(value);
    case "fraction":
    case "fractions":
      return percent(value);
    case "days":
      return days(value);
    case "ratio":
      return isNum(value) ? value.toFixed(2) : "—";
    default:
      return isNum(value) ? grouping.format(value) : "—";
  }
}

export function exactByUnit(value, unit) {
  if (unit === "₹") return inrExact(value);
  if (unit === "fraction" || unit === "fractions") return isNum(value) ? `${(value * 100).toFixed(2)}%` : "—";
  return byUnit(value, unit);
}

/** "+8.2%" / "−3.1%" from a fraction change. */
export function signedPercent(fraction, digits = 1) {
  if (!isNum(fraction)) return null;
  const v = fraction * 100;
  const sign = v > 0 ? "+" : v < 0 ? "−" : "";
  return `${sign}${Math.abs(v).toFixed(digits)}%`;
}

/** "+1.2 pp" from a difference of two fractions. */
export function signedPoints(diff, digits = 1) {
  if (!isNum(diff)) return null;
  const v = diff * 100;
  const sign = v > 0 ? "+" : v < 0 ? "−" : "";
  return `${sign}${Math.abs(v).toFixed(digits)} pp`;
}

export function parseIso(iso) {
  const [y, m, d] = String(iso).split("-").map(Number);
  return new Date(Date.UTC(y, (m || 1) - 1, d || 1));
}

export function shortDate(iso) {
  const d = parseIso(iso);
  return `${MONTHS[d.getUTCMonth()]} ${String(d.getUTCDate()).padStart(2, "0")}`;
}

export function monthName(iso, long = false) {
  const d = parseIso(iso);
  return long ? `${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}` : MONTHS[d.getUTCMonth()];
}

/** "Jun 1 – Jun 30, 2026", the date chip in the dashboard header. */
export function rangeLabel(start, end) {
  const a = parseIso(start);
  const b = parseIso(end);
  const left = `${MONTHS[a.getUTCMonth()]} ${a.getUTCDate()}`;
  const right = `${MONTHS[b.getUTCMonth()]} ${b.getUTCDate()}, ${b.getUTCFullYear()}`;
  return `${left} – ${right}`;
}

/** Axis label for a series bucket (day "Jun 03", ISO week → its Monday, month "Jun"). */
export function bucketLabel(period, granularity) {
  if (!period) return "";
  if (granularity === "month") return monthName(period.start);
  return shortDate(period.start);
}

export function relativeTime(iso) {
  if (!iso) return "";
  const then = new Date(iso).getTime();
  if (!Number.isFinite(then)) return "";
  const seconds = Math.max(0, Math.round((Date.now() - then) / 1000));
  if (seconds < 60) return "just now";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const daysAgo = Math.round(hours / 24);
  return `${daysAgo}d ago`;
}

export function titleCase(text) {
  return String(text ?? "")
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}
