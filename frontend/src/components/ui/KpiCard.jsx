import { Line, LineChart, ResponsiveContainer, YAxis } from "recharts";
import { Pill, Skeleton } from "./ui.jsx";
import styles from "./KpiCard.module.css";

/** Minimal sparkline: stroke 2, round caps, no axes (as in the Stitch KPI cards). */
export function Sparkline({ points, color }) {
  const data = (points || []).map((p, i) => ({ i, v: p.value }));
  if (data.filter((d) => d.v !== null && d.v !== undefined).length < 2) return <div className={styles.spark} />;
  return (
    <div className={styles.spark} aria-hidden="true">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 3, right: 2, bottom: 3, left: 2 }}>
          <YAxis hide domain={["dataMin", "dataMax"]} />
          <Line
            type="monotone"
            dataKey="v"
            stroke={color}
            strokeWidth={2}
            strokeLinecap="round"
            dot={false}
            isAnimationActive={false}
            connectNulls
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

/**
 * KPI card. `delta` is {text, tone}; `title` holds the exact value for hover.
 * When the KPI is unavailable for the period, `unavailable` explains why instead of showing a number.
 */
export default function KpiCard({ label, value, title, delta, spark, color, loading, unavailable, footnote, textValue }) {
  return (
    <div className={styles.card}>
      <div className={styles.label}>{label}</div>
      {loading ? (
        <>
          <Skeleton height={36} width="70%" style={{ marginBottom: 16 }} />
          <Skeleton height={32} />
        </>
      ) : unavailable ? (
        <p className={styles.unavailable}>{unavailable}</p>
      ) : (
        <>
          <div className={styles.row}>
            <span className={`${styles.value} ${textValue ? styles.textValue : ""} tabular`} title={title}>
              {value}
            </span>
            {delta?.text ? <Pill tone={delta.tone}>{delta.text}</Pill> : null}
          </div>
          {spark ? <Sparkline points={spark} color={color} /> : null}
          {footnote ? <p className={styles.footnote}>{footnote}</p> : null}
        </>
      )}
    </div>
  );
}
