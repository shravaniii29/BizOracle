import { useEffect } from "react";
import AppShell, { NAV } from "./components/layout/AppShell.jsx";
import { AppStateProvider } from "./lib/appState.jsx";
import { Link, RouterProvider, useRouter } from "./lib/router.jsx";
import Analyst from "./pages/Analyst.jsx";
import Anomalies from "./pages/Anomalies.jsx";
import Customers from "./pages/Customers.jsx";
import Forecasting from "./pages/Forecasting.jsx";
import Inventory from "./pages/Inventory.jsx";
import Landing from "./pages/Landing.jsx";
import Marketing from "./pages/Marketing.jsx";
import Overview from "./pages/Overview.jsx";
import Sales from "./pages/Sales.jsx";
import { Card } from "./components/ui/ui.jsx";

const PAGES = {
  "/app": Overview,
  "/app/sales": Sales,
  "/app/inventory": Inventory,
  "/app/customers": Customers,
  "/app/marketing": Marketing,
  "/app/forecasting": Forecasting,
  "/app/anomalies": Anomalies,
  "/app/analyst": Analyst,
};

function NotFound() {
  return (
    <Card>
      <h1 style={{ fontSize: "1.25rem", fontWeight: 700 }}>Page not found</h1>
      <p style={{ marginTop: 8, color: "var(--on-surface-variant)", fontSize: 14 }}>
        <Link to="/app" style={{ color: "var(--primary)" }}>
          Back to the overview
        </Link>
      </p>
    </Card>
  );
}

function Routes() {
  const { path } = useRouter();
  const clean = path.length > 1 ? path.replace(/\/+$/, "") : path;

  useEffect(() => {
    if (clean.startsWith("/app")) {
      const item = NAV.find((n) => n.to === clean);
      document.title = `${item ? item.label : "Dashboard"} — BizOracle`;
    }
  }, [clean]);

  if (!clean.startsWith("/app")) return <Landing />;
  const Page = PAGES[clean] || NotFound;
  return (
    <AppStateProvider>
      <AppShell>
        <Page />
      </AppShell>
    </AppStateProvider>
  );
}

export default function App() {
  return (
    <RouterProvider>
      <Routes />
    </RouterProvider>
  );
}
