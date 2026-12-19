// Shared helpers for turning API cards into KpiCard props.
import { byUnit, exactByUnit, signedPercent, signedPoints } from "../lib/format.js";

/** Props for KpiCard from a readCard() result. `previous` (optional) is a readCard() of the previous period. */
export function kpiProps(card, { tone = "primary", loading = false, error = null, previous = null } = {}) {
  if (loading) return { loading: true };
  if (error) return { unavailable: error.message };
  if (!card?.available) return { unavailable: card?.message || "Not available for this period." };
  if (card.value === null || card.value === undefined) {
    return { unavailable: `Not computed for this period (${card.reason || card.status}).` };
  }
  let text = null;
  let negative = false;
  const isRate = card.unit === "fraction";
  // Deltas compare calendar months (the previous month's value), as the "vs last month" label says.
  // The summary's own comparison uses the previous period of the same length, so it is not used here.
  if (previous?.available && typeof previous.value === "number") {
    if (isRate) {
      const diff = card.value - previous.value;
      text = signedPoints(diff);
      negative = diff < 0;
    } else if (previous.value !== 0) {
      const g = (card.value - previous.value) / Math.abs(previous.value);
      text = signedPercent(g);
      negative = g < 0;
    }
  }
  return {
    value: byUnit(card.value, card.unit),
    title: exactByUnit(card.value, card.unit),
    delta: text ? { text: `${text} vs last month`, tone: negative ? "error" : tone } : null,
  };
}
