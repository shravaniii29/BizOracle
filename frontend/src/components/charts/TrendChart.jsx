import { useId } from "react";
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { byUnit, exactByUnit } from "../../lib/format.js";
import styles from "./charts.module.css";

const GRID = "#33343d";
const AXIS_TEXT = "#9c96a6";

function TooltipBox({ active, payload, label, series }) {
  if (!active || !payload?.length) return null;
  const row = payload[0]?.payload || {};
  return (
    <div className={styles.tooltip}>
      <div className={styles.tooltipLabel}>
        {label}
        {row.complete === false ? <span className={styles.partial}> · partial</span> : null}
      </div>
      {series.filter((s) => row[s.key] !== null && row[s.key] !== undefined).map((s) => (
        <div key={s.key} className={styles.tooltipRow}>
          <span className={styles.tooltipDot} style={{ background: s.color }} />
          <span className={styles.tooltipName}>{s.label}</span>
          <span className={styles.tooltipValue}>{exactByUnit(row[s.key], s.unit)}</span>
        </div>
      ))}
    </div>
  );
}

/**
 * Line/area chart in the style of the Stitch "Revenue vs Expenses" card: dashed horizontal grid (#33343d, 3 3),
 * 2.5 px rounded strokes, area fill from 18 % to 0, monospace axis labels, no vertical axis line.
 * series: [{key, label, color, kind: "area" | "line", unit, dashed?}]
 * marker (optional): {x, label} draws a vertical reference line at that x-axis label (e.g. the data cutoff).
 */
export default function TrendChart({ data, series, height = 288, showYAxis = false, marker = null }) {
  const uid = useId().replace(/:/g, "");
  const unit = series[0]?.unit;
  return (
    <div className={styles.chart} style={{ height }}>
      <ResponsiveContainer width="100%" height="100%">
        <ComposedChart data={data} margin={{ top: 16, right: 8, bottom: 0, left: showYAxis ? 4 : 8 }}>
          <defs>
            {series
              .filter((s) => s.kind === "area")
              .map((s) => (
                <linearGradient key={s.key} id={`fill-${uid}-${s.key}`} x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0%" stopColor={s.color} stopOpacity={0.18} />
                  <stop offset="100%" stopColor={s.color} stopOpacity={0} />
                </linearGradient>
              ))}
          </defs>
          <CartesianGrid vertical={false} stroke={GRID} strokeDasharray="3 3" />
          <XAxis
            dataKey="label"
            tickLine={false}
            axisLine={{ stroke: "rgba(63, 60, 71, 0.15)" }}
            tick={{ fill: AXIS_TEXT, fontSize: 12, fontFamily: "var(--font-mono)" }}
            tickMargin={12}
            minTickGap={24}
            interval="preserveStartEnd"
          />
          <YAxis
            hide={!showYAxis}
            width={showYAxis ? 64 : 0}
            tickLine={false}
            axisLine={false}
            tick={{ fill: AXIS_TEXT, fontSize: 11, fontFamily: "var(--font-mono)" }}
            tickFormatter={(v) => byUnit(v, unit)}
          />
          <Tooltip
            cursor={{ stroke: "rgba(211, 187, 255, 0.25)", strokeWidth: 1 }}
            content={<TooltipBox series={series} />}
          />
          {marker ? (
            <ReferenceLine
              x={marker.x}
              stroke="#8e8898"
              strokeDasharray="4 4"
              label={{ value: marker.label, position: "insideTopRight", fill: AXIS_TEXT, fontSize: 11 }}
            />
          ) : null}
          {series.map((s) =>
            s.kind === "area" ? (
              <Area
                key={s.key}
                type="monotone"
                dataKey={s.key}
                stroke={s.color}
                strokeWidth={2.5}
                strokeLinecap="round"
                fill={`url(#fill-${uid}-${s.key})`}
                dot={false}
                activeDot={{ r: 4, fill: s.color, stroke: "#121318", strokeWidth: 2 }}
                isAnimationActive={false}
                connectNulls={false}
              />
            ) : (
              <Line
                key={s.key}
                type="monotone"
                dataKey={s.key}
                stroke={s.color}
                strokeWidth={2.5}
                strokeLinecap="round"
                strokeDasharray={s.dashed ? "6 5" : undefined}
                dot={false}
                activeDot={{ r: 4, fill: s.color, stroke: "#121318", strokeWidth: 2 }}
                isAnimationActive={false}
                connectNulls={false}
              />
            ),
          )}
        </ComposedChart>
      </ResponsiveContainer>
    </div>
  );
}
