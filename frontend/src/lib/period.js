// Periods offered by the dashboard: the complete calendar months inside the data window.
// Whole months keep every card valid (operating profit is month-only) and give a natural
// "vs last month" comparison, as in the Stitch dashboard.

const pad = (n) => String(n).padStart(2, "0");

function lastDay(year, month) {
  return new Date(Date.UTC(year, month, 0)).getUTCDate(); // month is 1-based here
}

/** [{key: "2026-06", start: "2026-06-01", end: "2026-06-30"}, …] in calendar order. */
export function completeMonths(window) {
  if (!window?.start || !window?.end) return [];
  const [sy, sm, sd] = window.start.split("-").map(Number);
  const [ey, em, ed] = window.end.split("-").map(Number);
  const out = [];
  let y = sy;
  let m = sm;
  while (y < ey || (y === ey && m <= em)) {
    const first = 1;
    const last = lastDay(y, m);
    const startsInside = !(y === sy && m === sm) || sd <= first;
    const endsInside = !(y === ey && m === em) || ed >= last;
    if (startsInside && endsInside) {
      out.push({ key: `${y}-${pad(m)}`, start: `${y}-${pad(m)}-01`, end: `${y}-${pad(m)}-${pad(last)}` });
    }
    m += 1;
    if (m > 12) {
      m = 1;
      y += 1;
    }
  }
  return out;
}

/** The month before `month` in the list, or null for the first month of the data. */
export function previousMonth(months, month) {
  const i = months.findIndex((m) => m.key === month?.key);
  return i > 0 ? months[i - 1] : null;
}
