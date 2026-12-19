import styles from "./ui.module.css";

const cx = (...names) => names.filter(Boolean).join(" ");

export function Card({ compact, hoverable, className, children, ...rest }) {
  return (
    <section className={cx(styles.card, compact && styles.compact, hoverable && styles.hoverable, className)} {...rest}>
      {children}
    </section>
  );
}

export function CardHeader({ title, subtitle, children, className }) {
  return (
    <div className={cx(styles.cardHead, className)}>
      <div>
        <h2 className={styles.cardTitle}>{title}</h2>
        {subtitle ? <p className={styles.cardSubtitle}>{subtitle}</p> : null}
      </div>
      {children ? <div className={styles.cardActions}>{children}</div> : null}
    </div>
  );
}

export function CardFooter({ children, className }) {
  return <div className={cx(styles.cardFoot, className)}>{children}</div>;
}

/** tone: primary | secondary | tertiary | error | muted. `badge` gives the square-cornered severity badge. */
export function Pill({ tone = "primary", badge = false, className, children, ...rest }) {
  return (
    <span className={cx(styles.pill, badge && styles.badge, styles[`tone-${tone}`], className)} {...rest}>
      {children}
    </span>
  );
}

export function Segmented({ options, value, onChange, label }) {
  return (
    <div className={styles.segmented} role="radiogroup" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          role="radio"
          aria-checked={value === o.value}
          className={cx(styles.segment, value === o.value && styles.segmentActive)}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Legend({ items }) {
  return (
    <div className={styles.legend}>
      {items.map((item) => (
        <span key={item.label} className={cx(styles.legendItem, item.dim && styles.legendItemDim)} title={item.title}>
          <span className={styles.dot} style={{ background: item.color }} />
          <span>{item.label}</span>
        </span>
      ))}
    </div>
  );
}

export function Dot({ color, className }) {
  return <span className={cx(styles.dot, className)} style={{ background: color }} />;
}

export function Skeleton({ height = 16, width = "100%", style }) {
  return <div className={styles.skeleton} style={{ height, width, ...style }} aria-hidden="true" />;
}

/** Loading, error and empty states for a block. */
export function StateMessage({ loading, error, empty, emptyText = "No data for this period.", onRetry, minHeight }) {
  if (loading) {
    return (
      <div className={styles.state} style={{ minHeight }} aria-busy="true">
        <Skeleton height={12} width="60%" />
        <Skeleton height={12} width="40%" />
        <span className="sr-only">Loading</span>
      </div>
    );
  }
  if (error) {
    return (
      <div className={cx(styles.state, styles.stateError)} style={{ minHeight }} role="alert">
        <span>{error.message || "Something went wrong."}</span>
        {onRetry ? (
          <button type="button" className={styles.retry} onClick={onRetry}>
            Try again
          </button>
        ) : null}
      </div>
    );
  }
  if (empty) {
    return (
      <div className={styles.state} style={{ minHeight }}>
        {emptyText}
      </div>
    );
  }
  return null;
}

export function SectionHead({ title, children, id }) {
  return (
    <div className={styles.sectionHead} id={id}>
      <h2 className={styles.sectionTitle}>{title}</h2>
      {children}
    </div>
  );
}

export function PageHead({ title, subtitle }) {
  return (
    <section className={styles.pageHead}>
      <h1 className={styles.pageTitle}>{title}</h1>
      {subtitle ? <p className={styles.pageSubtitle}>{subtitle}</p> : null}
    </section>
  );
}

export function Note({ children }) {
  return <p className={styles.note}>{children}</p>;
}

/**
 * columns: [{key, label, numeric?, render?(row)}]. The first column stays pinned when the table scrolls.
 */
export function DataTable({ columns, rows, rowKey, caption }) {
  return (
    <div className={styles.tableWrap}>
      <table className={styles.table}>
        {caption ? <caption className="sr-only">{caption}</caption> : null}
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c.key} scope="col" className={c.numeric ? styles.num : undefined}>
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={rowKey ? rowKey(row) : i}>
              {columns.map((c) => (
                <td key={c.key} className={cx(c.numeric && styles.num, c.mono && styles.mono, c.wrap && styles.wrap)}>
                  {c.render ? c.render(row) : row[c.key]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Horizontal bars for shares (return reasons, expense categories, customer status). */
export function ShareBars({ items, color = "var(--primary)" }) {
  const max = Math.max(...items.map((i) => i.fraction ?? 0), 0.0001);
  return (
    <div className={styles.bars}>
      {items.map((item) => (
        <div className={styles.barRow} key={item.label}>
          <span className={styles.barLabel}>{item.label}</span>
          <span className={styles.barValue}>{item.valueText}</span>
          <div className={styles.barTrack}>
            <div
              className={styles.barFill}
              style={{ width: `${Math.max(2, ((item.fraction ?? 0) / max) * 100)}%`, background: item.color || color }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

export { styles as uiStyles };
