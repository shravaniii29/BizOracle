import { useEffect, useState } from "react";
import { useAppState } from "../../lib/appState.jsx";
import { monthName, rangeLabel } from "../../lib/format.js";
import { Link, useRouter } from "../../lib/router.jsx";
import Icon from "../ui/Icon.jsx";
import Logo from "../ui/Logo.jsx";
import styles from "./AppShell.module.css";

export const NAV = [
  { to: "/app", icon: "space_dashboard", label: "Overview" },
  { to: "/app/sales", icon: "payments", label: "Sales & Revenue" },
  { to: "/app/inventory", icon: "inventory_2", label: "Inventory" },
  { to: "/app/customers", icon: "group", label: "Customer Insights" },
  { to: "/app/marketing", icon: "campaign", label: "Marketing" },
  { to: "/app/forecasting", icon: "insights", label: "Forecasting" },
  { to: "/app/anomalies", icon: "warning", label: "Anomaly Detection" },
  { to: "/app/analyst", icon: "psychology", label: "AI Analyst" },
];

function Sidebar({ open, onClose }) {
  const { path } = useRouter();
  const { health, meta } = useAppState();
  const online = health.status === "ok";
  const statusText =
    health.status === "checking" ? "Connecting" : online ? "Connected" : health.status === "offline" ? "API offline" : "API degraded";
  const dataWindow = meta?.window;

  return (
    <>
      <div className={`${styles.scrim} ${open ? styles.scrimOpen : ""}`} onClick={onClose} aria-hidden="true" />
      <aside className={`${styles.sidebar} ${open ? styles.sidebarOpen : ""}`} aria-label="Main navigation">
        <div className={styles.sidebarTop}>
          <div className={styles.wordmarkRow}>
            <Link to="/" className={styles.wordmark} aria-label="BizOracle home">
              <Logo size={64} />
              <span className={styles.wordmarkText}>BizOracle</span>
            </Link>
            <button type="button" className={styles.drawerClose} onClick={onClose} aria-label="Close menu">
              <Icon name="close" />
            </button>
          </div>
          <nav className={styles.nav}>
            {NAV.map((item) => {
              const active = item.to === "/app" ? path === "/app" || path === "/app/" : path.startsWith(item.to);
              return (
                <Link
                  key={item.to}
                  to={item.to}
                  onClick={onClose}
                  className={`${styles.navLink} ${active ? styles.navActive : ""}`}
                  aria-current={active ? "page" : undefined}
                >
                  <Icon name={item.icon} size="1.25rem" />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </nav>
        </div>
        <p style={{ margin: "0 0 0.75rem", padding: "0 0.75rem", fontSize: "0.6875rem", lineHeight: "1rem",
                    color: "var(--on-surface-variant)", opacity: 0.8 }}>
          Demo on synthetic fashion-retail data, not a real company.
        </p>
        <div className={styles.sidebarFoot}>
          <div className={styles.status}>
            <span className={`${styles.statusDot} ${online ? "" : styles.statusDotOff}`} />
            <span>{statusText}</span>
          </div>
          {dataWindow ? (
            <span className={styles.window}>
              {monthName(dataWindow.start)}–{monthName(dataWindow.end, true)}
            </span>
          ) : null}
        </div>
      </aside>
    </>
  );
}

function Header({ onMenu }) {
  const { navigate } = useRouter();
  const { meta, months, period, setPeriodKey, activeAlerts } = useAppState();
  const [query, setQuery] = useState("");
  const [searchOpen, setSearchOpen] = useState(false);

  const submit = (event) => {
    event.preventDefault();
    const q = query.trim();
    if (!q) return;
    setQuery("");
    setSearchOpen(false);
    navigate(`/app/analyst?q=${encodeURIComponent(q)}`);
  };

  const business = meta?.business?.name || "Fashion Retail";

  const searchField = (
    <form className={styles.searchForm} onSubmit={submit} role="search">
      <Icon name="search" size="1.125rem" className={styles.searchIcon} />
      <input
        className={styles.searchInput}
        type="search"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Search metrics, anomalies, or ask BizOracle..."
        aria-label="Ask BizOracle"
        maxLength={2000}
      />
    </form>
  );

  return (
    <header className={styles.header}>
      <div className={styles.headerRow}>
        <div className={styles.headerLeft}>
          <button type="button" className={styles.iconButton + " " + styles.menuButton} onClick={onMenu} aria-label="Open menu">
            <Icon name="menu" />
          </button>
          <div className={styles.business} title="Business">
            <Icon name="storefront" size="1.125rem" className={styles.primaryIcon} />
            <span className={styles.businessName}>{business}</span>
          </div>
        </div>

        <div className={styles.searchWide}>{searchField}</div>

        <div className={styles.controls}>
          <button
            type="button"
            className={`${styles.iconButton} ${styles.searchToggle}`}
            onClick={() => setSearchOpen((v) => !v)}
            aria-label="Ask BizOracle"
            aria-expanded={searchOpen}
          >
            <Icon name="search" />
          </button>
          <label className={styles.dateChip}>
            <Icon name="calendar_today" size="1rem" />
            <span className={styles.dateLong}>{period ? rangeLabel(period.start, period.end) : "Loading…"}</span>
            <span className={styles.dateShort}>{period ? monthName(period.start, true) : "…"}</span>
            <select
              className={styles.dateSelect}
              value={period?.key || ""}
              onChange={(e) => setPeriodKey(e.target.value)}
              aria-label="Period"
              disabled={!months.length}
            >
              {months.map((m) => (
                <option key={m.key} value={m.key}>
                  {monthName(m.start, true)}
                </option>
              ))}
            </select>
          </label>
          <button
            type="button"
            className={styles.iconButton + " " + styles.bell}
            onClick={() => navigate("/app#alerts")}
            aria-label={`Notifications: ${activeAlerts} active alert${activeAlerts === 1 ? "" : "s"}`}
            title={`${activeAlerts} active alert${activeAlerts === 1 ? "" : "s"}`}
          >
            <Icon name="notifications" />
            {activeAlerts > 0 ? <span className={styles.bellDot} /> : null}
          </button>
        </div>
      </div>
      {searchOpen ? <div className={styles.searchRow}>{searchField}</div> : null}
    </header>
  );
}

export default function AppShell({ children }) {
  const [open, setOpen] = useState(false);
  const { path } = useRouter();

  useEffect(() => setOpen(false), [path]);
  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => e.key === "Escape" && setOpen(false);
    document.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => {
      document.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
    };
  }, [open]);

  return (
    <div className={`theme-app ${styles.app}`}>
      <Sidebar open={open} onClose={() => setOpen(false)} />
      <div className={styles.content}>
        <Header onMenu={() => setOpen(true)} />
        <main className={styles.main}>{children}</main>
      </div>
    </div>
  );
}
