import { useEffect, useRef, useState } from "react";
import { Area, AreaChart, CartesianGrid, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, buildUrl } from "../api/client.js";
import heroSculpture from "../assets/hero-sculpture.png";
import Icon from "../components/ui/Icon.jsx";
import Logo from "../components/ui/Logo.jsx";
import { cardsById, growth, readSeries } from "../lib/data.js";
import { completeMonths, previousMonth } from "../lib/period.js";
import { count, exactByUnit, inr, monthName, percent, signedPercent, signedPoints } from "../lib/format.js";
import { Link, useRouter } from "../lib/router.jsx";
import { settle, useApi } from "../lib/useApi.js";
import styles from "./Landing.module.css";

const NAV = [
  ["home", "Home"],
  ["features", "Features"],
  ["how-it-works", "How It Works"],
  ["about", "About"],
];

function scrollTo(id) {
  if (id === "home") window.scrollTo({ top: 0, behavior: "smooth" });
  else document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ---------------------------------------------------------------- Header */
function Header() {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState("home");

  useEffect(() => {
    const ids = NAV.map(([id]) => id).filter((id) => id !== "home");
    const onScroll = () => {
      let current = "home";
      for (const id of ids) {
        const el = document.getElementById(id);
        if (el && el.getBoundingClientRect().top < 120) current = id;
      }
      setActive(current);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const go = (id) => {
    setOpen(false);
    scrollTo(id);
  };

  return (
    <header className={styles.header}>
      <div className={styles.headerInner}>
        <button type="button" className={styles.brand} onClick={() => go("home")} aria-label="BizOracle, back to top">
          <Logo size={64} />
          <span className={styles.wordmark}>BizOracle</span>
        </button>
        <nav className={styles.nav} aria-label="Sections">
          {NAV.map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => go(id)}
              className={`${styles.navLink} ${active === id ? styles.navActive : ""}`}
              aria-current={active === id ? "true" : undefined}
            >
              {label}
            </button>
          ))}
        </nav>
        <div className={styles.headerActions}>
          <Link to="/app" className={styles.headerCta}>
            Open Dashboard
          </Link>
          <button
            type="button"
            className={styles.menuButton}
            onClick={() => setOpen((v) => !v)}
            aria-label={open ? "Close menu" : "Open menu"}
            aria-expanded={open}
          >
            <Icon name={open ? "close" : "menu"} />
          </button>
        </div>
      </div>
      {open ? (
        <div className={styles.mobileMenu}>
          {NAV.map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => go(id)}
              className={`${styles.mobileLink} ${active === id ? styles.navActive : ""}`}
            >
              {label}
            </button>
          ))}
          <Link to="/app" className={styles.mobileCta}>
            Open Dashboard
            <Icon name="arrow_forward" size="18px" />
          </Link>
        </div>
      ) : null}
    </header>
  );
}

/* ---------------------------------------------------------------- Live data for the hero and the preview */
function useLanding() {
  return useApi(
    () =>
      api.meta().then((meta) => {
        const months = completeMonths(meta.window);
        const month = months[months.length - 1];
        const prev = month ? previousMonth(months, month) : null;
        return settle([
          month ? api.summary({ start: month.start, end: month.end }) : null,
          prev ? api.summary({ start: prev.start, end: prev.end }) : null,
          api.trends({ kpi: "net_sales", granularity: "week" }),
        ]).then(([now, before, trend]) => ({ meta, month, prev, now, before, trend }));
      }),
    [],
  );
}

/* ---------------------------------------------------------------- Hero sculpture: scroll-linked zoom */
const SCULPTURE_MAX_SCALE = 1.16; // scale reached after scrolling one hero height
const SCULPTURE_SMOOTHING = 0.12; // share of the remaining distance covered per frame

/**
 * Scales the element with scroll progress through the hero: 1 at the top, up to SCULPTURE_MAX_SCALE
 * one hero height down, and back to exactly 1 when scrolled up again. The value eases towards its target
 * each animation frame, so the motion stays smooth in both directions. Only `transform` changes,
 * so nothing reflows. With prefers-reduced-motion the sculpture stays at its original size.
 */
function useScrollZoom(targetRef, sectionRef) {
  useEffect(() => {
    const el = targetRef.current;
    const section = sectionRef.current;
    if (!el || !section) return undefined;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
    let current = 1;
    let frame = 0;

    const target = () => {
      if (reduced.matches) return 1;
      const distance = Math.max(section.offsetHeight, 1);
      const progress = Math.min(Math.max(window.scrollY / distance, 0), 1);
      const eased = progress * progress * (3 - 2 * progress); // smoothstep
      return 1 + (SCULPTURE_MAX_SCALE - 1) * eased;
    };
    const step = () => {
      const goal = target();
      current += (goal - current) * SCULPTURE_SMOOTHING;
      if (Math.abs(goal - current) < 0.0005) current = goal;
      el.style.transform = `scale(${current.toFixed(4)})`;
      frame = current === goal ? 0 : requestAnimationFrame(step);
    };
    const kick = () => {
      if (!frame) frame = requestAnimationFrame(step);
    };

    kick();
    window.addEventListener("scroll", kick, { passive: true });
    window.addEventListener("resize", kick);
    reduced.addEventListener?.("change", kick);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", kick);
      window.removeEventListener("resize", kick);
      reduced.removeEventListener?.("change", kick);
      el.style.transform = "";
    };
  }, [targetRef, sectionRef]);
}

/* ---------------------------------------------------------------- 1. Hero */
function Hero({ live }) {
  const sectionRef = useRef(null);
  const sculptureRef = useRef(null);
  useScrollZoom(sculptureRef, sectionRef);
  const { navigate } = useRouter();
  const meta = live.data?.meta;
  const months = meta ? completeMonths(meta.window).length : null;
  return (
    <section className={`${styles.container} ${styles.hero}`} id="home" ref={sectionRef}>
      <div className={styles.heroGrid}>
        <div className={styles.heroCopy}>
          <div className={styles.releasePill}>
            <span className={styles.pulseDot} />
            <span className={styles.releaseMain}>Agentic AI Business Intelligence</span>
            <span className={styles.releaseSep}>|</span>
            <span className={styles.releaseSub}>Fashion Retail Edition</span>
          </div>
          <h1 className={styles.heroTitle}>
            Turn Business Data Into <span className={styles.gradientText}>Decisive Action.</span>
          </h1>
          <p className={styles.heroText}>
            An intelligent business analytics platform that turns validated retail data into verified insights. Every
            figure comes from an audited KPI catalogue, and the AI Analyst answers only with numbers it can trace to a tool
            result. This demo runs on a synthetic fashion-retail dataset, not real company data.
          </p>
          <div className={styles.ctaRow}>
            <button type="button" className={styles.primaryCta} onClick={() => navigate("/app")}>
              <span>Open Dashboard</span>
              <Icon name="arrow_forward" size="18px" />
            </button>
            <button type="button" className={styles.secondaryCta} onClick={() => scrollTo("platform-preview")}>
              <Icon name="explore" size="18px" className={styles.accentIcon} />
              <span>Explore Platform</span>
            </button>
          </div>
          <div className={styles.trust}>
            <div className={styles.trustItem}>
              <span className={styles.trustValue}>{meta ? meta.kpis?.length ?? "—" : "—"}</span>
              <span className={styles.trustLabel}>Catalogue KPIs</span>
            </div>
            <span className={styles.trustSep}>•</span>
            <div className={styles.trustItem}>
              <span className={`${styles.trustValue} ${styles.tertiary}`}>{meta ? count(meta.filters?.products) : "—"}</span>
              <span className={styles.trustLabel}>Products Tracked</span>
            </div>
            <span className={styles.trustSep}>•</span>
            <div className={styles.trustItem}>
              <span className={`${styles.trustValue} ${styles.blue}`}>{months ? `${months} Months` : "—"}</span>
              <span className={styles.trustLabel}>
                {meta ? `of Data, ${monthName(meta.window.start)}–${monthName(meta.window.end, true)}` : "of Validated Data"}
              </span>
            </div>
          </div>
        </div>
        <div className={styles.heroVisual}>
          <div className={styles.heroGlow} aria-hidden="true" />
          <div className={styles.heroImageBox} ref={sculptureRef}>
            <img
              src={heroSculpture}
              alt="BizOracle 3D metallic geometric sculpture"
              className={styles.heroImage}
              draggable="false"
            />
          </div>
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- 2. Platform preview (live) */
function PreviewChartTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  return (
    <div className={styles.chartTip}>
      Week of {row.label}
      {row.complete ? "" : " (partial)"} • {inr(row.value)}
    </div>
  );
}

function PlatformPreview({ live }) {
  const { navigate } = useRouter();
  const { data, loading, error } = live;
  const now = cardsById(data?.now?.value?.cards);
  const before = cardsById(data?.before?.value?.cards);
  const series = readSeries(data?.trend?.value);
  const peak = series.reduce((best, p) => (p.value !== null && p.complete && (!best || p.value > best.value) ? p : best), null);
  const month = data?.month;
  const gate = data?.meta?.data?.gate;
  const offline = Boolean(error) || (!loading && !data?.now?.value);

  const kpi = (id) => now[id];
  const salesGrowth = growth(kpi("net_sales")?.value, before.net_sales?.value);
  const marginChange =
    typeof kpi("gross_margin")?.value === "number" && typeof before.gross_margin?.value === "number"
      ? kpi("gross_margin").value - before.gross_margin.value
      : null;
  const ordersGrowth = growth(kpi("orders")?.value, before.orders?.value);

  return (
    <section className={`${styles.container} ${styles.section} ${styles.bordered}`} id="platform-preview">
      <div className={styles.sectionIntro}>
        <div className={styles.eyebrowPill}>
          <span className={styles.eyebrowTertiary}>Operational Omniscience</span>
        </div>
        <h2 className={styles.h2}>Architected for High-Stakes Decisions.</h2>
        <p className={styles.lead}>
          Validated data, audited KPIs and a grounded AI Analyst, unified into one command center for confident decisions.
        </p>
      </div>

      <div className={styles.cockpit}>
        <div className={styles.windowBar}>
          <div className={styles.windowLeft}>
            <span className={styles.windowDot} />
            <span className={styles.windowDot} />
            <span className={styles.windowDot} />
            <span className={styles.windowUrl}>bizoracle://fashion-retail/overview</span>
          </div>
          <div className={styles.windowRight}>
            <span className={offline ? styles.streamOff : styles.streamOn}>
              <span className={styles.streamDot} /> {offline ? "API offline" : "Live data"}
            </span>
            <span className={styles.windowChip}>{gate ? `Data gate: ${gate}` : month ? monthName(month.start, true) : "—"}</span>
          </div>
        </div>

        <div className={styles.console}>
          <div className={styles.consoleMain}>
            <div className={styles.miniKpis}>
              <div className={styles.miniKpi}>
                <span className={styles.miniLabel}>Net Sales{month ? `, ${monthName(month.start)}` : ""}</span>
                <div className={styles.miniValue} title={exactByUnit(kpi("net_sales")?.value, "₹")}>
                  {offline ? "—" : inr(kpi("net_sales")?.value)}
                </div>
                <span className={`${styles.miniNote} ${salesGrowth < 0 ? styles.negative : styles.positive}`}>
                  <Icon name={salesGrowth < 0 ? "trending_down" : "trending_up"} size="14px" />
                  {signedPercent(salesGrowth) ? `${signedPercent(salesGrowth)} vs ${data?.prev ? monthName(data.prev.start) : "previous"}` : "No previous month"}
                </span>
              </div>
              <div className={styles.miniKpi}>
                <span className={styles.miniLabel}>Gross Margin</span>
                <div className={`${styles.miniValue} ${styles.tertiary}`}>{offline ? "—" : percent(kpi("gross_margin")?.value)}</div>
                <span className={styles.miniNote}>
                  {signedPoints(marginChange) ? `${signedPoints(marginChange)} vs ${data?.prev ? monthName(data.prev.start) : "previous"}` : "Gross profit ÷ net sales"}
                </span>
              </div>
              <div className={styles.miniKpi}>
                <span className={styles.miniLabel}>Orders</span>
                <div className={`${styles.miniValue} ${styles.blue}`}>{offline ? "—" : count(kpi("orders")?.value)}</div>
                <span className={`${styles.miniNote} ${styles.accent}`}>
                  {signedPercent(ordersGrowth) ? `${signedPercent(ordersGrowth)} vs ${data?.prev ? monthName(data.prev.start) : "previous"}` : "Distinct orders"}
                </span>
              </div>
            </div>

            <div className={styles.chartCard}>
              <div className={styles.chartHead}>
                <div>
                  <h3 className={styles.chartTitle}>Weekly Net Sales</h3>
                  <p className={styles.chartSub}>
                    {data?.meta
                      ? `${monthName(data.meta.window.start, true)} – ${monthName(data.meta.window.end, true)}, from the analytics API.`
                      : "From the analytics API."}
                  </p>
                </div>
                <div className={styles.chartLegend}>
                  <span className={styles.legendBlue}>
                    <span className={styles.legendLine} /> Net Sales
                  </span>
                  <span className={styles.legendGold}>
                    <span className={styles.legendDotGold} /> Peak Week
                  </span>
                </div>
              </div>
              <div className={styles.chartArea}>
                {series.length ? (
                  <>
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={series} margin={{ top: 12, right: 6, bottom: 0, left: 6 }}>
                        <defs>
                          <linearGradient id="landing-fill" x1="0" x2="0" y1="0" y2="1">
                            <stop offset="0%" stopColor="#a879ff" stopOpacity={0.16} />
                            <stop offset="100%" stopColor="#a879ff" stopOpacity={0} />
                          </linearGradient>
                        </defs>
                        <CartesianGrid vertical={false} stroke="#30313B" strokeDasharray="3 3" />
                        <XAxis dataKey="label" hide />
                        <YAxis hide domain={["dataMin", "dataMax"]} />
                        <Tooltip content={<PreviewChartTooltip />} cursor={{ stroke: "rgba(168,121,255,0.3)" }} />
                        <Area
                          type="monotone"
                          dataKey="value"
                          stroke="#668DFF"
                          strokeWidth={3}
                          strokeLinecap="round"
                          fill="url(#landing-fill)"
                          dot={false}
                          isAnimationActive={false}
                        />
                        {peak ? <ReferenceDot x={peak.label} y={peak.value} r={5} fill="#e3c282" stroke="#08090D" strokeWidth={2} /> : null}
                      </AreaChart>
                    </ResponsiveContainer>
                    {peak ? (
                      <div className={styles.floatingTag}>
                        Peak week • {peak.label} • {inr(peak.value)}
                      </div>
                    ) : null}
                  </>
                ) : (
                  <div className={styles.chartEmpty}>
                    {loading ? "Loading live data…" : "Start the BizOracle backend to see live data here."}
                  </div>
                )}
              </div>
            </div>
          </div>

          <div className={styles.agentFeed}>
            <div>
              <div className={styles.feedHead}>
                <div className={styles.feedTitle}>
                  <Icon name="psychology" size="20px" className={styles.accentIcon} />
                  <span>Analyst Reasoning Steps</span>
                </div>
                <span className={styles.feedTag}>VERIFIED</span>
              </div>
              <div className={styles.feed}>
                <div className={styles.feedItem}>
                  <div className={styles.feedMeta}>
                    <span>STEP 1: PLAN &amp; CALL TOOLS</span>
                  </div>
                  <p className={styles.feedText}>
                    The question is mapped to catalogue KPIs, periods and filters, then answered by calling the analytics
                    tools. The model never computes a figure itself.
                  </p>
                  <div className={styles.feedOk}>
                    <Icon name="check_circle" size="14px" /> Tools only, no free-form numbers
                  </div>
                </div>
                <div className={`${styles.feedItem} ${styles.feedItemActive}`}>
                  <div className={`${styles.feedMeta} ${styles.accent}`}>
                    <span>STEP 2: VERIFY &amp; CITE</span>
                  </div>
                  <p className={styles.feedText}>
                    Every number in the draft answer is matched to a cited tool result before the answer is shown.
                  </p>
                  <div className={styles.feedButtons}>
                    <button type="button" className={styles.feedPrimary} onClick={() => navigate("/app/analyst")}>
                      Open AI Analyst
                    </button>
                    <button type="button" className={styles.feedSecondary} onClick={() => navigate("/app")}>
                      View Dashboard
                    </button>
                  </div>
                </div>
              </div>
            </div>
            <button
              type="button"
              className={styles.consoleInput}
              onClick={() => navigate(`/app/analyst?q=${encodeURIComponent("Which categories are underperforming, and why?")}`)}
            >
              <span className={styles.prompt}>&gt;</span>
              <span className={styles.consoleText}>Which categories are underperforming, and why?</span>
              <Icon name="send" size="18px" className={styles.accentIcon} />
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- 3. Features */
const FEATURES = [
  {
    icon: "monitoring",
    iconClass: "blue",
    gradient: "gBlue",
    title: "Business Performance Analytics",
    text: "Understand net sales, realised revenue, orders, average order value, units and gross margin, by category, channel and payment method.",
    foot: "Audited KPI Catalogue",
    to: "/app",
  },
  {
    icon: "radar",
    iconClass: "accentSecondary",
    gradient: "gTertiary",
    title: "Anomaly Detection",
    text: "Isolation Forest models flag unusual days for the business, each category and each product, and show the deviations behind every flag.",
    foot: "Isolation Forest",
    to: "/app/anomalies",
  },
  {
    icon: "insights",
    iconClass: "accentText",
    gradient: "gAccentBlue",
    title: "Predictive Intelligence",
    text: "XGBoost forecasts daily net sales per category for the week after the data cutoff, compared with seasonal-naive and weekday-average baselines in a rolling backtest.",
    foot: "XGBoost Forecast",
    to: "/app/forecasting",
  },
  {
    icon: "group_work",
    iconClass: "teal",
    gradient: "gTeal",
    title: "Customer Intelligence & Retention",
    text: "Track new and active customers, repeat rate, revenue per customer and customer status, including who has gone inactive.",
    foot: "Customer Activity",
    to: "/app/customers",
  },
  {
    icon: "account_tree",
    iconClass: "tertiaryText",
    gradient: "gGold",
    title: "Root Cause Investigation",
    text: "Compare any two periods and split the change by category or product, so you can see which members drove the difference.",
    foot: "Period Contributions",
    to: "/app/analyst",
  },
  {
    icon: "bolt",
    iconClass: "accentText",
    gradient: "gAccentBlue",
    title: "Grounded AI Analyst",
    text: "Ask questions in plain language and get answers with observed facts, hypotheses and recommendations, each figure cited and verified.",
    foot: "Grounded & Verified",
    to: "/app/analyst",
  },
];

function Features() {
  const { navigate } = useRouter();
  return (
    <section className={`${styles.container} ${styles.section}`} id="features">
      <div className={styles.featuresHead}>
        <div>
          <span className={styles.eyebrow}>Decisive Capabilities</span>
          <h2 className={styles.h2}>What BizOracle Helps You Do</h2>
        </div>
        <p className={styles.featuresLead}>
          Built to replace static spreadsheets and disconnected reports with verified, explainable business intelligence.
        </p>
      </div>
      <div className={styles.featureGrid}>
        {FEATURES.map((f) => {
          return (
            <div key={f.title} className={styles.featureCard}>
              <div className={`${styles.featureLine} ${styles[f.gradient]}`} />
              <div>
                <div className={`${styles.featureIcon} ${styles[f.iconClass]}`}>
                  <Icon name={f.icon} size="26px" />
                </div>
                <h3 className={styles.featureTitle}>{f.title}</h3>
                <p className={styles.featureText}>{f.text}</p>
              </div>
              <button type="button" className={styles.featureFoot} onClick={() => navigate(f.to)}>
                <span>{f.foot}</span>
                <Icon name="arrow_forward" size="18px" />
              </button>
            </div>
          );
        })}
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- 4. How it works */
const STEPS = [
  {
    n: "01",
    tone: "stepAccent",
    title: "Validate Business Data",
    text: "Raw sales, returns, inventory, customer, marketing and expense data is cleaned, validated and gated. Rows that fail are quarantined, and every cleaning action is logged.",
    tags: ["Validation Gate", "Quarantine"],
  },
  {
    n: "02",
    tone: "stepGold",
    title: "Compute Audited KPIs",
    text: "A catalogue of KPI definitions with fixed formulas, units and coverage rules computes every figure, backed by verified daily marts.",
    tags: ["KPI Catalogue", "Marts"],
  },
  {
    n: "03",
    tone: "stepBlue",
    title: "Investigate With the AI Analyst",
    text: "A LangGraph agent turns each question into analytics tool calls: KPIs, trends, rankings and period comparisons.",
    tags: ["LangGraph", "Tool Calls"],
  },
  {
    n: "04",
    tone: "stepAccentStrong",
    title: "Verify & Answer",
    text: "A grounding check matches every number to a cited result. Unsupported drafts fall back to a verified summary instead of guessing.",
    tags: ["Grounding Check", "Citations"],
  },
];

function HowItWorks() {
  return (
    <section className={`${styles.container} ${styles.section} ${styles.bordered}`} id="how-it-works">
      <div className={styles.sectionIntroNarrow}>
        <span className={styles.eyebrow}>Architecture Pipeline</span>
        <h2 className={styles.h2}>How BizOracle Works</h2>
        <p className={styles.leadSmall}>From raw business records to verified, cited answers in four systematic stages.</p>
      </div>
      <div className={styles.timeline}>
        <div className={styles.timelineLine} aria-hidden="true" />
        <div className={styles.stepsGrid}>
          {STEPS.map((s) => (
            <div key={s.n} className={styles.step}>
              <div className={`${styles.stepNumber} ${styles[s.tone]}`}>{s.n}</div>
              <h3 className={styles.stepTitle}>{s.title}</h3>
              <p className={styles.stepText}>{s.text}</p>
              <div className={styles.tags}>
                {s.tags.map((t) => (
                  <span key={t} className={styles.tag}>
                    {t}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- 5. AI-powered intelligence */
function Specialists() {
  const { navigate } = useRouter();
  return (
    <section className={`${styles.container} ${styles.section}`} id="about">
      <div className={styles.agentsGrid}>
        <div className={styles.agentsCopy}>
          <div className={styles.eyebrowPillAccent}>
            <span>Specialized Components</span>
          </div>
          <h2 className={styles.h2}>
            Not Just an LLM Chatbot.
            <br />
            <span className={styles.gradientText2}>An Analyst Grounded in Your Data.</span>
          </h2>
          <p className={styles.agentsText}>
            Generic language models can produce plausible but unsupported figures. BizOracle's Analyst obtains numbers only by
            calling deterministic analytics tools, and a verifier checks every figure before an answer is shown.
          </p>
          <div className={styles.agentCards}>
            <div className={styles.agentCard}>
              <div className={`${styles.agentIcon} ${styles.agentIconAccent}`}>
                <Icon name="security" size="20px" />
              </div>
              <div>
                <div className={styles.agentRow}>
                  <h4 className={styles.agentName}>Analytics Tool Layer</h4>
                  <span className={`${styles.agentTag} ${styles.tagEmerald}`}>Deterministic</span>
                </div>
                <p className={styles.agentText}>
                  Catalogue KPIs, trends, rankings and period comparisons computed from validated data, each with a result ID.
                </p>
              </div>
            </div>
            <div className={styles.agentCard}>
              <div className={`${styles.agentIcon} ${styles.agentIconGold}`}>
                <Icon name="calculate" size="20px" />
              </div>
              <div>
                <div className={styles.agentRow}>
                  <h4 className={styles.agentName}>LangGraph Analyst</h4>
                  <span className={`${styles.agentTag} ${styles.tagAmber}`}>Tool-Only</span>
                </div>
                <p className={styles.agentText}>
                  Plans each question, calls the tools and drafts an answer that cites the results it used.
                </p>
              </div>
            </div>
            <div className={styles.agentCard}>
              <div className={`${styles.agentIcon} ${styles.agentIconBlue}`}>
                <Icon name="gavel" size="20px" />
              </div>
              <div>
                <div className={styles.agentRow}>
                  <h4 className={styles.agentName}>Grounding Verifier</h4>
                  <span className={`${styles.agentTag} ${styles.tagBlue}`}>Every Number Checked</span>
                </div>
                <p className={styles.agentText}>
                  Matches each figure in the draft to a cited tool result, and falls back to a verified summary if any
                  number is unsupported.
                </p>
              </div>
            </div>
          </div>
        </div>

        <div className={styles.consensus}>
          <div className={styles.consensusHead}>
            <div className={styles.consensusTitle}>
              <span className={styles.pingDot} />
              <span>Illustrative Flow</span>
            </div>
            <span className={styles.consensusMeta}>How an answer is produced</span>
          </div>
          <div className={styles.dialogue}>
            <div className={styles.msg}>
              <div className={`${styles.msgAvatar} ${styles.avatarAccent}`}>Q</div>
              <div className={styles.msgBubble}>
                <div className={`${styles.msgWho} ${styles.accent}`}>Your Question</div>
                <p className={styles.msgText}>Which categories are underperforming, and why?</p>
              </div>
            </div>
            <div className={`${styles.msg} ${styles.msgIndent}`}>
              <div className={`${styles.msgAvatar} ${styles.avatarGold}`}>T</div>
              <div className={`${styles.msgBubble} ${styles.bubbleGold}`}>
                <div className={`${styles.msgWho} ${styles.tertiary}`}>Tool Call</div>
                <p className={styles.msgText}>
                  <code className={styles.inlineCode}>underperforming_categories()</code> runs the growth and return-rate
                  tests for every category.
                </p>
              </div>
            </div>
            <div className={styles.msg}>
              <div className={`${styles.msgAvatar} ${styles.avatarBlue}`}>A</div>
              <div className={`${styles.msgBubble} ${styles.bubbleActive}`}>
                <div className={`${styles.msgWho} ${styles.blue}`}>Verified Answer</div>
                <p className={`${styles.msgText} ${styles.msgStrong}`}>
                  The answer lists the failing categories and the tests they failed, citing the tool result for each figure.
                </p>
                <div className={styles.msgFoot}>
                  <span className={styles.emerald}>Grounding check: every number matched</span>
                  <button type="button" className={styles.msgLink} onClick={() => navigate("/app/analyst")}>
                    Try It →
                  </button>
                </div>
              </div>
            </div>
          </div>
          <div className={styles.consensusFoot}>
            <span>
              Citations: <code className={styles.hash}>kpi:… / tool:…</code>
            </span>
            <span>Numbers come only from tool results</span>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- 6. Conversion */
function Conversion() {
  const { navigate } = useRouter();
  return (
    <section className={`${styles.container} ${styles.section} ${styles.ctaSection}`}>
      <div className={styles.ctaCard}>
        <div className={styles.ctaGlowA} aria-hidden="true" />
        <div className={styles.ctaGlowB} aria-hidden="true" />
        <div className={styles.ctaInner}>
          <div className={styles.goldTag}>
            <Icon name="verified" size="16px" />
            <span>Immediate Executive Clarity</span>
          </div>
          <h2 className={styles.ctaTitle}>Make Every Business Decision Count.</h2>
          <p className={styles.ctaText}>
            Bring clarity to your fashion retail data and move forward with confidence. Explore the live dashboard, or ask
            the AI Analyst a question.
          </p>
          <div className={styles.ctaForm}>
            <button type="button" className={styles.ctaButton} onClick={() => navigate("/app")}>
              <span>Open Dashboard</span>
              <Icon name="arrow_forward" size="16px" />
            </button>
          </div>
          <div className={styles.reassurance}>
            <span>
              <Icon name="lock" size="16px" className={styles.accentIcon} />
              Validated Data Pipeline
            </span>
            <span className={styles.reassuranceSep}>•</span>
            <span>
              <Icon name="bolt" size="16px" className={styles.tertiaryIcon} />
              Grounded AI Answers
            </span>
            <span className={styles.reassuranceSep}>•</span>
            <span>
              <Icon name="no_accounts" size="16px" className={styles.blueIcon} />
              No Sign-up Required
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ---------------------------------------------------------------- Footer */
function Footer({ live }) {
  const meta = live.data?.meta;
  const gate = meta?.data?.gate;
  return (
    <footer className={styles.footer}>
      <div className={styles.footerInner}>
        <div className={styles.footerGrid}>
          <div className={styles.footerBrand}>
            <div className={styles.footerLogo}>
              <Logo size={64} />
              <span className={styles.footerWordmark}>BizOracle</span>
            </div>
            <p className={styles.footerText}>
              Agentic AI business intelligence for fashion retail: validated data, an audited KPI catalogue and a grounded
              AI Analyst.
            </p>
            <div className={styles.footerBadge}>
              <span className={styles.footerBadgeDot} />
              {gate ? `Data validation gate: ${gate}` : "Validated Fashion Retail Dataset"}
            </div>
          </div>
          <div>
            <h4 className={styles.footerHeading}>Platform</h4>
            <ul className={styles.footerList}>
              <li><Link to="/app">Overview</Link></li>
              <li><Link to="/app/sales">Sales &amp; Revenue</Link></li>
              <li><Link to="/app/inventory">Inventory</Link></li>
              <li><Link to="/app/customers">Customer Insights</Link></li>
            </ul>
          </div>
          <div>
            <h4 className={styles.footerHeading}>Intelligence</h4>
            <ul className={styles.footerList}>
              <li><Link to="/app/marketing">Marketing</Link></li>
              <li><Link to="/app/analyst">AI Analyst</Link></li>
              <li><Link to="/app/anomalies">Anomaly Detection</Link></li>
              <li><Link to="/app/forecasting">Forecasting</Link></li>
            </ul>
          </div>
          <div>
            <h4 className={styles.footerHeading}>Data</h4>
            <ul className={styles.footerList}>
              <li><span className={styles.footerMuted}>Fashion Retail Dataset</span></li>
              <li>
                <span className={styles.footerMuted}>
                  {meta ? `${monthName(meta.window.start, true)} – ${monthName(meta.window.end, true)}` : "Data Window"}
                </span>
              </li>
              <li><span className={styles.footerMuted}>{meta ? `${meta.kpis?.length} Catalogue KPIs` : "KPI Catalogue"}</span></li>
              <li><a href={buildUrl("/api/health")} target="_blank" rel="noreferrer">API Status</a></li>
            </ul>
          </div>
        </div>
        <div className={styles.footerBottom}>
          <p>© 2026 BizOracle. Agentic AI business intelligence. Demo built on synthetic data; no real company or customer records.</p>
          <div className={styles.footerLinks}>
            <button type="button" onClick={() => scrollTo("features")}>Features</button>
            <button type="button" onClick={() => scrollTo("how-it-works")}>How It Works</button>
            <Link to="/app">Dashboard</Link>
          </div>
        </div>
      </div>
    </footer>
  );
}

export default function Landing() {
  const live = useLanding();
  useEffect(() => {
    document.title = "BizOracle — Agentic AI Business Intelligence";
  }, []);
  return (
    <div className={`theme-landing ${styles.page}`}>
      <Header />
      <main className={styles.main}>
        <div className={styles.ambient} aria-hidden="true">
          <div className={styles.ambientA} />
          <div className={styles.ambientB} />
          <div className={styles.ambientC} />
        </div>
        <Hero live={live} />
        <PlatformPreview live={live} />
        <Features />
        <HowItWorks />
        <Specialists />
        <Conversion />
      </main>
      <Footer live={live} />
    </div>
  );
}
