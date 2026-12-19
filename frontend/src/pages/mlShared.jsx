// Pieces shared by the Forecasting and Anomaly Detection pages.
import Icon from "../components/ui/Icon.jsx";
import { Card, StateMessage } from "../components/ui/ui.jsx";
import { parseIso } from "../lib/format.js";
import S from "./ml.module.css";

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function longDate(iso) {
  const d = parseIso(iso);
  return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`;
}

/** The data-cutoff warning: shown whenever the data is older than a day. */
export function StaleBanner({ data, text, children }) {
  if (!data) return null;
  return (
    <div className={S.banner} role="note">
      <Icon name="history" size="1.25rem" className={S.bannerIcon} />
      <div>
        <div className={S.bannerTitle}>
          Data cutoff: {longDate(data.cutoff)}
          {data.stale ? ` · ${data.days_since_cutoff} days ago` : ""}
        </div>
        <p className={S.bannerText}>{(data.stale && text) || data.notice || "The data is current."}</p>
        {children ? <p className={S.bannerText}>{children}</p> : null}
      </div>
    </div>
  );
}

export function Disclaimer({ title, children }) {
  return (
    <div className={`${S.banner} ${S.disclaimer}`} role="note">
      <Icon name="info" size="1.25rem" className={S.bannerIcon} />
      <div>
        <div className={S.bannerTitle}>{title}</div>
        <p className={S.bannerText}>{children}</p>
      </div>
    </div>
  );
}

/** Loading / not-trained / error state for a whole ML page. */
export function MlState({ loading, error, onRetry }) {
  if (loading) {
    return (
      <Card>
        <StateMessage loading minHeight={200} />
      </Card>
    );
  }
  if (error?.type === "model_unavailable") {
    return (
      <Card>
        <div className={S.unavailable}>
          <strong style={{ color: "var(--on-surface)" }}>The models are not available yet.</strong>
          <span>{error.message}</span>
          <span>Train them from the project folder, then restart the backend:</span>
          <code>.venv\Scripts\python.exe -m ml.training.train --business fashion_retail</code>
        </div>
      </Card>
    );
  }
  return (
    <Card>
      <StateMessage error={error} onRetry={onRetry} minHeight={200} />
    </Card>
  );
}

/** A labelled native select, styled as the dashboard's chips. */
export function SelectChip({ label, value, onChange, options, icon }) {
  return (
    <label className={S.select}>
      {icon ? <Icon name={icon} size="1rem" /> : null}
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)} aria-label={label}>
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
      <Icon name="expand_more" size="1rem" className={S.selectChevron} />
    </label>
  );
}
