import { useState } from "react";
import { api } from "../api/client.js";
import CategoryDonut, { SERIES_COLORS } from "../components/charts/CategoryDonut.jsx";
import TrendChart from "../components/charts/TrendChart.jsx";
import Icon from "../components/ui/Icon.jsx";
import KpiCard from "../components/ui/KpiCard.jsx";
import {
  Card,
  CardFooter,
  CardHeader,
  Dot,
  Legend,
  PageHead,
  Pill,
  SectionHead,
  Segmented,
  StateMessage,
} from "../components/ui/ui.jsx";
import { useAppState } from "../lib/appState.jsx";
import { cardsById, mergeSeries, rankingRows, readKpi, readSeries } from "../lib/data.js";
import { kpiProps } from "./common.js";
import { inr, monthName, percent, relativeTime, titleCase } from "../lib/format.js";
import { useRouter } from "../lib/router.jsx";
import { settle, useApi } from "../lib/useApi.js";
import styles from "./Overview.module.css";

const COLORS = { secondary: "#b4c5ff", tertiary: "#e3c282", primary: "#d3bbff" };

function greeting() {
  const h = new Date().getHours();
  if (h < 12) return "Good morning.";
  if (h < 17) return "Good afternoon.";
  return "Good evening.";
}

export const SUGGESTED_QUESTIONS = [
  "Which categories are underperforming, and why?",
  "Which products performed best by net sales?",
  "Which expenses rose month over month?",
];

function useKpiCards(period, previous) {
  return useApi(() => {
    if (!period) return null;
    const range = { start: period.start, end: period.end };
    const prev = previous ? { start: previous.start, end: previous.end } : null;
    return settle([
      api.summary(range),
      prev ? api.summary(prev) : null,
      api.kpi("operating_profit", range),
      prev ? api.kpi("operating_profit", prev) : null,
      api.kpi("repeat_rate", range),
      prev ? api.kpi("repeat_rate", prev) : null,
      api.trends({ kpi: "net_sales", granularity: "month" }),
      api.trends({ kpi: "orders", granularity: "month" }),
      api.trends({ kpi: "operating_profit", granularity: "month" }),
      api.trends({ kpi: "repeat_rate", granularity: "month" }),
    ]);
  }, [period?.key]);
}

function KpiRow({ period, previous }) {
  const { data, loading } = useKpiCards(period, previous);
  const [summary, summaryPrev, opNow, opPrev, rrNow, rrPrev, tSales, tOrders, tProfit, tRepeat] = data || [];
  const now = cardsById(summary?.value?.cards);
  const before = cardsById(summaryPrev?.value?.cards);

  return (
    <section className={styles.kpis} aria-label="Key metrics">
      <KpiCard
        label="Net Sales"
        {...kpiProps(now.net_sales, { tone: "secondary", loading, error: summary?.error, previous: before.net_sales })}
        spark={readSeries(tSales?.value)}
        color={COLORS.secondary}
      />
      <KpiCard
        label="Operating Profit"
        {...kpiProps(readKpi(opNow?.value), { tone: "tertiary", loading, error: opNow?.error, previous: readKpi(opPrev?.value) })}
        spark={readSeries(tProfit?.value)}
        color={COLORS.tertiary}
      />
      <KpiCard
        label="Total Orders"
        {...kpiProps(now.orders, { tone: "primary", loading, error: summary?.error, previous: before.orders })}
        spark={readSeries(tOrders?.value)}
        color={COLORS.primary}
      />
      <KpiCard
        label="Repeat Rate"
        {...kpiProps(readKpi(rrNow?.value), { tone: "secondary", loading, error: rrNow?.error, previous: readKpi(rrPrev?.value) })}
        spark={readSeries(tRepeat?.value)}
        color={COLORS.secondary}
      />
    </section>
  );
}

function RevenueExpenses({ meta }) {
  const [granularity, setGranularity] = useState("month");
  const { data, loading, error, reload } = useApi(
    () =>
      Promise.all([
        api.trends({ kpi: "net_sales", granularity }),
        granularity === "month" ? api.trends({ kpi: "opex", granularity: "month" }) : null,
      ]),
    [granularity],
  );
  const rows = data ? mergeSeries({ revenue: readSeries(data[0]), expenses: readSeries(data[1]) }) : [];
  const monthly = granularity === "month";
  const dataWindow = meta?.window;
  const series = [
    { key: "revenue", label: "Net sales", color: COLORS.secondary, kind: "area", unit: "₹" },
    ...(monthly ? [{ key: "expenses", label: "Operating expenses", color: COLORS.tertiary, kind: "line", unit: "₹" }] : []),
  ];

  return (
    <Card className={styles.span8}>
      <CardHeader
        title="Revenue vs Expenses"
        subtitle={
          dataWindow
            ? `Net sales alongside operating expenditure, ${monthName(dataWindow.start, true)} – ${monthName(dataWindow.end, true)}`
            : "Net sales alongside operating expenditure"
        }
      >
        <Legend
          items={[
            { label: "Revenue", color: COLORS.secondary },
            {
              label: "Expenses",
              color: COLORS.tertiary,
              dim: !monthly,
              title: monthly ? undefined : "Expenses are recorded monthly: switch to Monthly to compare",
            },
          ]}
        />
        <Segmented
          label="Granularity"
          value={granularity}
          onChange={setGranularity}
          options={[
            { value: "week", label: "Weekly" },
            { value: "month", label: "Monthly" },
          ]}
        />
      </CardHeader>
      {loading || error ? (
        <StateMessage loading={loading} error={error} onRetry={reload} minHeight={288} />
      ) : (
        <TrendChart data={rows} series={series} height={288} />
      )}
      {!monthly && !loading && !error ? (
        <p className={styles.chartNote}>Expenses are recorded monthly, so they appear in the Monthly view.</p>
      ) : null}
    </Card>
  );
}

function SalesByCategory({ period }) {
  const { data, loading, error, reload } = useApi(
    () => (period ? api.categories({ start: period.start, end: period.end }) : null),
    [period?.key],
  );
  const rows = rankingRows(data?.ranking).filter((r) => typeof r.value === "number");
  const total = rows.reduce((sum, r) => sum + r.value, 0);
  const items = rows.map((r, i) => ({
    label: titleCase(r.member),
    value: r.value,
    share: r.share ?? (total ? r.value / total : null),
    color: SERIES_COLORS[i % SERIES_COLORS.length],
  }));

  return (
    <Card className={styles.span4}>
      <div className={styles.donutHead}>
        <h2 className={styles.cardTitle}>Sales by Category</h2>
        <p className={styles.cardSubtitle}>
          Net sales distribution across categories{period ? `, ${monthName(period.start, true)}` : ""}
        </p>
      </div>
      {loading || error || !items.length ? (
        <StateMessage loading={loading} error={error} empty={!items.length} onRetry={reload} minHeight={240} />
      ) : (
        <>
          <CategoryDonut items={items} centerValue={inr(total)} />
          <div className={styles.legendList}>
            {items.map((item) => (
              <div key={item.label} className={styles.legendRow}>
                <span className={styles.legendName}>
                  <Dot color={item.color} />
                  {item.label}
                </span>
                <span className={styles.legendValue}>{percent(item.share, 0)}</span>
              </div>
            ))}
          </div>
        </>
      )}
    </Card>
  );
}

function Alerts() {
  const { alerts, alertsLoading, alertsFailed, activeAlerts } = useAppState();
  const { navigate } = useRouter();
  return (
    <section>
      <SectionHead title="Business Intelligence Alerts" id="alerts">
        {!alertsLoading ? (
          <Pill tone={activeAlerts ? "error" : "muted"}>{activeAlerts} Active</Pill>
        ) : null}
      </SectionHead>
      <div className={styles.alerts}>
        {alertsLoading && !alerts.length
          ? [0, 1, 2].map((i) => (
              <Card compact key={i}>
                <StateMessage loading />
              </Card>
            ))
          : alerts.map((alert) => (
              <Card compact hoverable key={alert.id} className={styles.alert}>
                <div>
                  <div className={styles.alertHead}>
                    <h3 className={styles.alertTitle}>{alert.title}</h3>
                    <Pill badge tone={alert.count ? alert.tone : "muted"}>
                      {alert.loaded ? (alert.count ? `${alert.count} flagged` : "Clear") : "Unavailable"}
                    </Pill>
                  </div>
                  <p className={styles.alertText}>{alert.loaded ? alert.description : "This signal could not be loaded."}</p>
                </div>
                <div className={styles.alertFoot}>
                  <span className={styles.alertMetric} style={{ color: alert.count ? `var(--${alert.tone})` : undefined }}>
                    {alert.metric}
                  </span>
                  <button
                    type="button"
                    className={styles.investigate}
                    onClick={() => navigate(`/app/analyst?q=${encodeURIComponent(alert.question)}`)}
                  >
                    <span>Investigate</span>
                    <span aria-hidden="true">→</span>
                  </button>
                </div>
              </Card>
            ))}
      </div>
      {alertsFailed ? <p className={styles.chartNote}>Some signals could not be loaded from the API.</p> : null}
    </section>
  );
}

function AskBizOracle() {
  const { navigate } = useRouter();
  const [question, setQuestion] = useState("");
  const submit = (event) => {
    event.preventDefault();
    const q = question.trim();
    if (q) navigate(`/app/analyst?q=${encodeURIComponent(q)}`);
  };
  return (
    <Card className={styles.span7}>
      <div>
        <div className={styles.askHead}>
          <div className={styles.askIcon}>
            <Icon name="psychology" size="1.25rem" />
          </div>
          <div>
            <h2 className={styles.cardTitle}>Ask BizOracle</h2>
            <p className={styles.cardSubtitleTight}>Your AI-powered business analyst</p>
          </div>
        </div>
        <div className={styles.insight}>
          <p className={styles.insightText}>
            Ask about sales, margins, products, inventory, customers, marketing or expenses. The Analyst answers only with
            figures from the analytics tools, and every number is checked against the result it cites.
          </p>
          <div className={styles.insightFoot}>Grounded answers with citations</div>
        </div>
        <div className={styles.chips}>
          {SUGGESTED_QUESTIONS.map((q) => (
            <button key={q} type="button" className={styles.chip} onClick={() => setQuestion(q)}>
              {q}
            </button>
          ))}
        </div>
      </div>
      <form className={styles.askInput} onSubmit={submit}>
        <Icon name="psychology_alt" size="1.25rem" className={styles.askInputIcon} />
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask anything about your business performance..."
          aria-label="Ask BizOracle"
          maxLength={2000}
        />
        <button type="submit" className={styles.send} aria-label="Submit question" disabled={!question.trim()}>
          <Icon name="arrow_upward" size="1.125rem" />
        </button>
      </form>
    </Card>
  );
}

const ACTIVITY_DOTS = ["var(--primary)", "var(--secondary)", "var(--tertiary)"];

function RecentActivity() {
  const { navigate } = useRouter();
  const { data, loading, error, reload } = useApi(() => api.conversations(3), []);
  const items = (data || []).slice(0, 3);
  return (
    <Card className={styles.span5}>
      <div>
        <div className={styles.activityHead}>
          <h2 className={styles.cardTitle}>Recent Activity</h2>
          <p className={styles.cardSubtitle}>Your latest questions to the AI Analyst</p>
        </div>
        {loading || error || !items.length ? (
          <StateMessage
            loading={loading}
            error={error}
            onRetry={reload}
            empty={!items.length}
            emptyText="No questions yet. Ask BizOracle to start a conversation."
          />
        ) : (
          <div className={styles.activity}>
            {items.map((c, i) => (
              <button
                type="button"
                key={c.id}
                className={styles.activityItem}
                onClick={() => navigate(`/app/analyst?c=${encodeURIComponent(c.id)}`)}
              >
                <span className={styles.activityText}>
                  <span className={styles.activityDot} style={{ background: ACTIVITY_DOTS[i % 3] }} />
                  <span>{c.title || "Conversation"}</span>
                </span>
                <span className={styles.activityTime}>{relativeTime(c.updated_at)}</span>
              </button>
            ))}
          </div>
        )}
      </div>
      <CardFooter>
        <span>Conversations in this browser</span>
        <span className={styles.mono}>{items.length ? `${items.length} recent` : "—"}</span>
      </CardFooter>
    </Card>
  );
}

export default function Overview() {
  const { meta, period, previous, metaError, reloadMeta } = useAppState();
  if (metaError) {
    return (
      <Card>
        <StateMessage error={metaError} onRetry={reloadMeta} minHeight={200} />
      </Card>
    );
  }
  return (
    <>
      <PageHead
        title={greeting()}
        subtitle={
          period
            ? `Here's what's happening with your business in ${monthName(period.start, true)}${previous ? `, compared with ${monthName(previous.start, true)}` : ""}.`
            : "Here's what's happening with your business."
        }
      />
      <KpiRow period={period} previous={previous} />
      <section className={styles.grid12}>
        <RevenueExpenses meta={meta} />
        <SalesByCategory period={period} />
      </section>
      <Alerts />
      <section className={styles.grid12}>
        <AskBizOracle />
        <RecentActivity />
      </section>
    </>
  );
}
