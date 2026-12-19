import { api } from "../api/client.js";
import KpiCard from "../components/ui/KpiCard.jsx";
import { Card, CardHeader, DataTable, Note, PageHead, Pill, StateMessage } from "../components/ui/ui.jsx";
import { useAppState } from "../lib/appState.jsx";
import { cardsById } from "../lib/data.js";
import { count, days, monthName, titleCase } from "../lib/format.js";
import { settle, useApi } from "../lib/useApi.js";
import { kpiProps } from "./common.js";
import L from "./layout.module.css";

const REASONS = {
  below_reorder: ["Below reorder", "error"],
  days_of_cover_below_7: ["Cover < 7 days", "tertiary"],
  stockout_last_7_days: ["Stockout (7d)", "secondary"],
};

export default function Inventory() {
  const { period, previous } = useAppState();
  const { data, loading, error, reload } = useApi(() => {
    if (!period) return null;
    return settle([
      api.inventory({ start: period.start, end: period.end }),
      previous ? api.inventory({ start: previous.start, end: previous.end }) : null,
    ]);
  }, [period?.key]);
  const [now, before] = data || [];
  const inv = now?.value;
  const results = inv?.status?.result?.results || [];
  const asOf = inv?.status?.result?.as_of;
  const below = results.find((r) => r.kpi_id === "below_reorder");
  const shortage = results.find((r) => r.kpi_id === "shortage_list");
  const cover = results.find((r) => r.kpi_id === "days_of_cover");
  const cards = cardsById(inv?.cards);
  const prevCards = cardsById(before?.value?.cards);

  const asCard = (value, unit, status, reason) => ({ available: Boolean(inv), value, unit, status, reason });

  return (
    <>
      <PageHead
        title="Inventory"
        subtitle={period ? `Stock position as of ${asOf || period.end}; stockout rate for ${monthName(period.start, true)}.` : ""}
      />
      <section className={L.kpis} aria-label="Inventory metrics">
        <KpiCard
          label="Stockout Rate"
          {...kpiProps(cards.stockout_rate, { tone: "secondary", loading, error: now?.error, previous: prevCards.stockout_rate })}
        />
        <KpiCard
          label="Below Reorder Point"
          {...kpiProps(asCard(below?.counts?.below_reorder ?? below?.members_total, "count", below?.status), {
            tone: "primary",
            loading,
            error: now?.error,
          })}
          footnote={below ? `of ${count(below.counts?.products_on_as_of)} products` : null}
        />
        <KpiCard
          label="Shortage List"
          {...kpiProps(asCard(shortage?.members_total, "count", shortage?.status), { tone: "tertiary", loading, error: now?.error })}
          footnote="Below reorder, under 7 days of cover, or a recent stockout"
        />
        <KpiCard
          label="Days of Cover"
          {...kpiProps(asCard(cover?.value, "days", cover?.status, cover?.reason), { tone: "secondary", loading, error: now?.error })}
          footnote="All products: total stock ÷ mean daily units sold (28 days)"
        />
      </section>

      <section className={`${L.grid12} ${L.stackUntilXl}`}>
        <Card className={L.span7}>
          <CardHeader title="Shortage List" subtitle={asOf ? `As of ${asOf}, lowest cover first` : ""} />
          {loading || error || !(shortage?.rows || []).length ? (
            <StateMessage
              loading={loading}
              error={error || now?.error}
              onRetry={reload}
              empty={!(shortage?.rows || []).length}
              emptyText="No product is on the shortage list."
            />
          ) : (
            <>
              <DataTable
                caption="Products on the shortage list"
                rowKey={(r) => r.member}
                rows={shortage.rows}
                columns={[
                  { key: "member", label: "Product", mono: true },
                  { key: "category", label: "Category", render: (r) => titleCase(r.category) },
                  { key: "value", label: "Cover", numeric: true, render: (r) => (r.value == null ? "No demand" : days(r.value)) },
                  { key: "closing_stock", label: "Stock", numeric: true, render: (r) => count(r.closing_stock) },
                  { key: "reorder_point", label: "Reorder at", numeric: true, render: (r) => count(r.reorder_point) },
                  {
                    key: "reasons",
                    label: "Reasons",
                    wrap: true,
                    render: (r) => (
                      <span className={L.reasons}>
                        {(r.reasons || []).map((k) => (
                          <Pill key={k} badge tone={REASONS[k]?.[1] || "muted"}>
                            {REASONS[k]?.[0] || titleCase(k)}
                          </Pill>
                        ))}
                      </span>
                    ),
                  },
                ]}
              />
              {shortage.members_total > shortage.rows.length ? (
                <Note>
                  Showing {shortage.rows.length} of {count(shortage.members_total)} products.
                </Note>
              ) : null}
            </>
          )}
        </Card>

        <Card className={L.span5}>
          <CardHeader title="Below Reorder Point" subtitle={asOf ? `As of ${asOf}, largest shortfall first` : ""} />
          {loading || error || !(below?.rows || []).length ? (
            <StateMessage
              loading={loading}
              error={error || now?.error}
              onRetry={reload}
              empty={!(below?.rows || []).length}
              emptyText="No product is below its reorder point."
            />
          ) : (
            <DataTable
              caption="Products below their reorder point"
              rowKey={(r) => r.member}
              rows={below.rows}
              columns={[
                { key: "member", label: "Product", mono: true },
                { key: "category", label: "Category", render: (r) => titleCase(r.category) },
                { key: "value", label: "Stock", numeric: true, render: (r) => count(r.value) },
                { key: "shortfall", label: "Shortfall", numeric: true, render: (r) => count(r.shortfall) },
              ]}
            />
          )}
        </Card>
      </section>
    </>
  );
}
