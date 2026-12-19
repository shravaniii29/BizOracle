import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from "recharts";
import { inrExact, percent } from "../../lib/format.js";
import styles from "./charts.module.css";

export const SERIES_COLORS = ["#d3bbff", "#b4c5ff", "#e3c282", "#a879ff", "#668dff", "#c5a8ff", "#4a4453"];

function DonutTooltip({ active, payload, format }) {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className={styles.tooltip}>
      <div className={styles.tooltipLabel}>{d.label}</div>
      <div className={styles.tooltipRow}>
        <span className={styles.tooltipDot} style={{ background: d.color }} />
        <span className={styles.tooltipName}>{percent(d.share)}</span>
        <span className={styles.tooltipValue}>{format(d.value)}</span>
      </div>
    </div>
  );
}

/**
 * The Stitch donut: 176 px square, ring radius 38/100 with a 12/100 stroke, starting at 12 o'clock and running
 * clockwise, with the total in the centre (text-xl bold + text-xs label).
 * items: [{label, value, share, color}]
 */
export default function CategoryDonut({ items, centerValue, centerLabel = "Total", size = 176, format = inrExact }) {
  const outer = (size / 100) * 44;
  const inner = (size / 100) * 32;
  return (
    <div className={styles.donutWrap}>
      <div className={styles.donut} style={{ width: size, height: size }}>
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={items}
              dataKey="value"
              nameKey="label"
              cx="50%"
              cy="50%"
              innerRadius={inner}
              outerRadius={outer}
              startAngle={90}
              endAngle={-270}
              stroke="none"
              isAnimationActive={false}
            >
              {items.map((item) => (
                <Cell key={item.label} fill={item.color} />
              ))}
            </Pie>
            <Tooltip content={<DonutTooltip format={format} />} />
          </PieChart>
        </ResponsiveContainer>
        <div className={styles.donutCenter}>
          <span className={styles.donutValue}>{centerValue}</span>
          <span className={styles.donutLabel}>{centerLabel}</span>
        </div>
      </div>
    </div>
  );
}
