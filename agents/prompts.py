"""Prompts for the Analyst agent (CP 3.4).

Three kinds of model call use these texts (T1 package 1): understanding the question and planning the tools in one
call (intake), choosing tool calls (act, with the tool schemas and the KPI catalogue), and writing the answer
(compose, with a short prompt: no tool schemas, catalogue, tool guide or tool rules). Facts about the data (window,
as-of date, latest complete and mature months) are filled in from the loaded dataset, never typed in here as numbers
the model could repeat without a source.
"""

import json

from analytics import periods as P
from analytics.tools import TOOLS, list_kpis

MAX_PLAN_STEPS = 4


def data_facts(ds) -> str:
    window = ds.window
    complete = P.last_complete_month(window)
    mature = P.latest_mature_month(window)
    return (f"Business: Fashion Retail (one business). Data window: {window[0].isoformat()} to "
            f"{window[1].isoformat()}. Data as-of date: {window[1].isoformat()}; there is no data after it, and it "
            f"is not today's date. Latest complete month: {complete.label} ({complete.start.isoformat()} to "
            f"{complete.end.isoformat()}). Latest month with mature return rates: {mature.label}. Marketing "
            "efficiency figures are acquisition-channel attribution, never return on ad spend (ROAS).")


def defaults(ds) -> str:
    complete = P.last_complete_month(ds.window)
    return (f"Defaults, always stated as assumptions: \"revenue\" without a definition means net realised revenue "
            f"(kpi net_realised_revenue); no period given means {complete.label} "
            f"({complete.start.isoformat()} to {complete.end.isoformat()}); \"as of\" without a date means "
            f"{ds.window[1].isoformat()}.")


def catalogue_summary() -> str:
    """One line per KPI: id, name, unit, kind, dimensions, parameters and period rules."""
    lines = []
    for e in list_kpis()["result"]["kpis"]:
        parts = [e["kpi_id"], e["name"], f"unit {e['unit']}", e["kind"]]
        if e["dimensions"]:
            parts.append("dims " + ",".join(e["dimensions"]))
        if e["params"]:
            parts.append("params " + ",".join(
                f"{name}{'(required)' if spec['required'] else ''}" for name, spec in e["params"].items()))
        if e["as_of"]:
            parts.append(f"as-of KPI: start=end, history >= {e['min_history_days']} days")
        if e["month_only"]:
            parts.append(f"one calendar month only ({e['month_only']})")
        lines.append(" | ".join(parts))
    return "\n".join(lines)


TOOL_GUIDE = """Which tool to use:
- one value for a period: get_kpi (as-of KPIs take start = end)
- how a KPI moved over time: get_trend (day, week or month; not for as-of or ranking KPIs)
- best or worst members (categories, products, channels...): rank (prefer category; product rankings of cost KPIs \
are slow)
- what changed between two periods and which members drove the change: compare_periods with by=<dimension> \
(additive KPIs only)
- underperforming categories: underperforming_categories
- stock, reorder and days of cover: inventory_status
- active and inactive customers: customer_activity
- operating expenses that rose: expense_changes (one calendar month)
- marketing CTR, CPC, attributed CAC and 30-day cohort revenue per channel: marketing_efficiency
- how reliable the data is (validation, quarantine, duplicates): data_quality_context
- what KPIs exist: list_kpis (the catalogue is also listed below)"""


RULES = """Rules:
- Use only the tools. You have no database, SQL, files or web access, and you must never calculate a figure \
yourself: every number you state must be copied from a tool result.
- Dates must be inside the data window. Periods are YYYY-MM-DD dates; a whole month is its first and last day.
- If a tool returns an error, read its message and allowed values, and correct the call. Do not repeat a call \
that already succeeded.
- Stop calling tools when you have the evidence needed."""


def intake_messages(ds, question: str, history_text: str) -> list:
    """Intake and plan in one call: the route, the assumptions, and (for answerable questions) the tool plan."""
    system = f"""You are the BizOracle Analyst, answering questions about one Fashion Retail business from its \
analytics tools.
{data_facts(ds)}
{defaults(ds)}

{TOOL_GUIDE}

Decide how to handle the user's question and reply with JSON only:
{{"route": "answer" | "clarify" | "refuse",
  "assumptions": ["..."],
  "plan": [{{"step": "...", "tool": "<tool name>"}}],
  "clarification": {{"question": "...", "options": ["...", "..."]}},
  "refusal_reason": "..."}}
- "answer": the tools can answer it (use the defaults above when something is unspecified, and list them as \
assumptions).
- "clarify": only when readings that change the answer cannot be settled by the defaults (for example an unknown \
product, or "best" with no measure). Give one question and two to four options.
- "refuse": forecasts or predictions, data outside the window, SQL or raw data, other businesses, or anything the \
tools cannot measure. Give a short reason.
- "plan" (only for "answer"): every tool call the answer needs, in order, one step per call (a separate step for \
each period, member or KPI that needs its own call), at most {MAX_PLAN_STEPS} steps. Tool names: {", ".join(TOOLS)}. \
You do not call the tools here.
Do not state any figure in this reply."""
    user = (f"Earlier in this conversation:\n{history_text}\n\n" if history_text else "") + f"Question: {question}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def act_messages(ds, question: str, assumptions: list, plan: list, history_text: str) -> list:
    system = f"""You are the BizOracle Analyst. Gather evidence for the question by calling the analytics tools.
{data_facts(ds)}
{defaults(ds)}

{TOOL_GUIDE}

{RULES}

KPI catalogue (id | name | unit | kind | dimensions | parameters | period rules):
{catalogue_summary()}"""
    plan_text = "\n".join(f"{i}. {s['step']} ({s['tool']})" for i, s in enumerate(plan, 1)) or "no plan"
    user = ((f"Earlier in this conversation:\n{history_text}\n\n" if history_text else "")
            + f"Question: {question}\nAssumptions: {'; '.join(assumptions) or 'none'}\nPlan:\n{plan_text}")
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


ANSWER_FORMAT = """Now write the answer from the tool results above. Reply with JSON only:
{"observed": [{"text": "...", "citations": ["<tool_id or result_id>"]}],
 "hypotheses": [{"text": "...", "citations": ["..."]}],
 "recommendations": [{"text": "...", "citations": []}],
 "assumptions": ["..."]}

Rules for the answer:
- observed: facts only, each citing the tool_id or result_id (kpi:...) of the result its numbers come from. Name \
the metric and the period in each fact (for example "Net realised revenue in 2026-06 was ...").
- Figures copied from a result, including its components such as gross sales, discounts or refunds, are facts: put \
them in observed with their metric names; hypotheses are possible explanations.
- Every number must be copied from the results cited by that same item, written in these formats: money as ₹ with \
2 decimals and thousands separators (₹1,234.50); rates as percentages with 1 decimal (8.8%; a value of 0.0876 is \
8.8%); counts as whole numbers (1,234); days as a whole number when whole, otherwise 1 decimal; ratios with 2 \
decimals. Never round money to whole rupees, never compute differences, sums or percentages yourself.
- Do not present a value whose status is not "ok" (not_mature, insufficient_data, undefined, incomplete_period) as \
a fact; say that it is not available and why.
- Causes are hypotheses, never observed facts. Write hypotheses as possibilities ("may", "could"), citing the \
evidence that suggests them. Do not use words like "because" or "due to" in observed.
- recommendations: concrete actions; no numbers unless they come from a result you cite in that item.
- assumptions: the defaults or readings you used (period, metric definition).
- If the evidence is not enough to answer, say so in observed, citing the results you have."""


def compose_messages(ds, question: str, assumptions: list, history_text: str, exchange: list) -> list:
    """The short compose prompt: the data facts and defaults, the question, the tool calls and their results (with
    their tool_id and result_id values, so citations work), and ANSWER_FORMAT. No tool schemas, KPI catalogue, tool
    guide or tool-selection rules: the answer is written from the results."""
    system = f"""You are the BizOracle Analyst. Write the final answer to the question from the analytics tool \
results below; no more tools can be called.
{data_facts(ds)}
{defaults(ds)}"""
    user = ((f"Earlier in this conversation:\n{history_text}\n\n" if history_text else "")
            + f"Question: {question}\nAssumptions: {'; '.join(assumptions) or 'none'}")
    evidence = [m for m in exchange
                if m.get("role") == "tool" or (m.get("role") == "assistant" and m.get("tool_calls"))]
    return ([{"role": "system", "content": system}, {"role": "user", "content": user}] + evidence
            + [{"role": "user", "content": ANSWER_FORMAT}])


def history_text(history: list) -> str:
    """Earlier turns as text: each question and its answer (with citations), most recent last."""
    return "\n\n".join(f"Q: {turn['question']}\nA: {turn['markdown'].strip()}" for turn in history)


def parse_json_object(content):
    """The first JSON object in a model reply, or None."""
    if not isinstance(content, str) or "{" not in content or "}" not in content:
        return None
    try:
        value = json.loads(content[content.index("{"):content.rindex("}") + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None
