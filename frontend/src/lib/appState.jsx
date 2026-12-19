// Shared dashboard state: the data window from /api/meta, the selected month, API health and the
// alerts (used by the Overview cards and the header bell on every page).
import { createContext, useContext, useEffect, useMemo, useState } from "react";
import { api } from "../api/client.js";
import { buildAlerts } from "./data.js";
import { completeMonths, previousMonth } from "./period.js";
import { settle, useApi } from "./useApi.js";

const AppContext = createContext(null);
const PERIOD_KEY = "bizoracle.period";

function storedPeriod() {
  try {
    return sessionStorage.getItem(PERIOD_KEY);
  } catch {
    return null;
  }
}

export function AppStateProvider({ children }) {
  const meta = useApi(() => api.meta(), []);
  const months = useMemo(() => completeMonths(meta.data?.window), [meta.data]);
  const [periodKey, setPeriodKey] = useState(storedPeriod);
  const [health, setHealth] = useState({ status: "checking" });

  const period = months.find((m) => m.key === periodKey) || months[months.length - 1] || null;
  const previous = period ? previousMonth(months, period) : null;

  useEffect(() => {
    if (!period) return;
    try {
      sessionStorage.setItem(PERIOD_KEY, period.key);
    } catch {
      /* ignore */
    }
  }, [period]);

  useEffect(() => {
    let alive = true;
    const check = () =>
      api.health().then(
        (data) => alive && setHealth({ status: data?.status || "ok", data }),
        (error) => alive && setHealth({ status: error.status === 0 ? "offline" : "degraded", data: error.data }),
      );
    check();
    const timer = setInterval(check, 60000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);

  const alertsState = useApi(() => {
    if (!period) return null;
    const range = { start: period.start, end: period.end };
    return settle([api.categories(range), api.inventory(range), api.expenses({ month: period.key })]).then(
      ([categories, inventory, expenses]) => ({
        alerts: buildAlerts({ categories: categories.value, inventory: inventory.value, expenses: expenses.value }),
        failed: [categories, inventory, expenses].some((r) => r.error),
      }),
    );
  }, [period?.key]);

  const alerts = alertsState.data?.alerts || [];
  const activeAlerts = alerts.filter((a) => a.count > 0).length;

  const value = {
    meta: meta.data,
    metaError: meta.error,
    metaLoading: meta.loading,
    reloadMeta: meta.reload,
    months,
    period,
    previous,
    setPeriodKey,
    health,
    alerts,
    alertsLoading: alertsState.loading,
    alertsFailed: Boolean(alertsState.error || alertsState.data?.failed),
    activeAlerts,
  };
  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useAppState() {
  return useContext(AppContext);
}
