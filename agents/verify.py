"""Deterministic answer verification for the Analyst (CP 3.4; decisions A-4 and A-11).

The model writes its answer as JSON:

    {"observed":        [{"text": "...", "citations": ["tool:…" | "kpi:…", ...]}],
     "hypotheses":      [{"text": "...", "citations": [...]}],
     "recommendations": [{"text": "...", "citations": [...]}],
     "assumptions":     ["..."]}

`verify_answer` passes it only if all of these hold:
1. the JSON has this shape (`parse_answer`), with at least one Observed item;
2. every Observed item cites at least one result, and every citation is a result of this conversation;
3. per statement: every number in an item is supported by the results cited by that item
   (`analytics.grounding.check_grounding` on the item alone). Hypotheses and recommendations without citations may
   therefore contain no numbers;
4. the whole answer (all items and assumptions) is grounded against everything it cites;
5. no number in any section (observed, hypotheses, recommendations) is supported only by a value whose status is
   not "ok" (not mature, insufficient data, undefined, incomplete period) (G1-a: all sections, not only Observed);
6. no Observed item states a cause ("because", "due to", ... see CAUSAL_MARKERS): causes are hypotheses.

The report also gives, for every number, the result and field it matched (`grounding`, G1-b), and non-blocking
warnings (`warnings`, G1-c): `label_mismatch` when the metric named nearest before a number is not the label of
any field the number matched (for example "discounts of ₹X" where ₹X is the refunds field). Warnings never fail an
answer and never trigger a retry.

What this does not prove: that a supported number is attached to the right claim in the sentence, or that the
cited result is the right one for the question (the scope of check_grounding, CP 3.3). Per-statement checking
narrows this: a number must come from the results cited next to it; the label warning flags likely mix-ups.

Also here: the data notes (built from the cited results, never written by the model), the citation map, the
deterministic fallback answer used after two failed verifications (only result values, formatted by code), and
Markdown rendering.
"""

import copy
import json
import re

from analytics.grounding import check_grounding

SECTIONS = ("observed", "hypotheses", "recommendations")
ALLOWED_KEYS = SECTIONS + ("assumptions",)
MAX_ITEM_CHARS = 600
MAX_NOTES = 12
NOT_OK = ("not_mature", "insufficient_data", "undefined", "incomplete_period")
CAUSAL_MARKERS = ("because", "due to", "caused", "causing", "as a result of", "resulted in", "results from",
                  "led to", "leads to", "owing to", "thanks to", "attributable to")
_CAUSAL = re.compile(r"\b(" + "|".join(re.escape(m) for m in CAUSAL_MARKERS) + r")\b", re.IGNORECASE)


# ---------- parsing ----------

def parse_answer(content) -> tuple:
    """(answer, problems). Accepts the JSON alone or inside a ```json fence."""
    if not isinstance(content, str) or "{" not in content or "}" not in content:
        return None, [{"code": "not_json", "detail": "the answer must be one JSON object"}]
    text = content[content.index("{"):content.rindex("}") + 1]
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as error:
        return None, [{"code": "not_json", "detail": f"invalid JSON: {error.msg} at position {error.pos}"}]
    if not isinstance(raw, dict):
        return None, [{"code": "not_json", "detail": "the answer must be a JSON object"}]
    problems = [{"code": "unknown_key", "detail": f"unexpected key {k!r}"} for k in raw if k not in ALLOWED_KEYS]
    answer = {"observed": [], "hypotheses": [], "recommendations": [], "assumptions": []}
    for section in SECTIONS:
        items = raw.get(section, [])
        if not isinstance(items, list):
            problems.append({"code": "bad_shape", "section": section, "detail": f"{section} must be a list"})
            continue
        for position, item in enumerate(items):
            if isinstance(item, str):
                item = {"text": item}
            text = item.get("text") if isinstance(item, dict) else None
            citations = item.get("citations", []) if isinstance(item, dict) else None
            if not isinstance(text, str) or not text.strip():
                problems.append({"code": "bad_shape", "section": section, "item": position,
                                 "detail": "each item needs a non-empty text"})
                continue
            if len(text) > MAX_ITEM_CHARS:
                problems.append({"code": "too_long", "section": section, "item": position,
                                 "detail": f"items are at most {MAX_ITEM_CHARS} characters"})
            if not isinstance(citations, list) or not all(isinstance(c, str) for c in citations):
                problems.append({"code": "bad_shape", "section": section, "item": position,
                                 "detail": "citations must be a list of result IDs"})
                citations = []
            answer[section].append({"text": text.strip(), "citations": list(dict.fromkeys(citations))})
    assumptions = raw.get("assumptions", [])
    if not isinstance(assumptions, list) or not all(isinstance(a, str) for a in assumptions):
        problems.append({"code": "bad_shape", "section": "assumptions", "detail": "assumptions must be a list of text"})
    else:
        answer["assumptions"] = [a.strip() for a in assumptions if a.strip()]
    if not answer["observed"]:
        problems.append({"code": "no_observations", "detail": "give at least one Observed item"})
    return answer, problems


# ---------- results ----------

def index_results(envelopes) -> dict:
    """Every citable ID of the conversation: tool IDs map to their envelopes, KPI result IDs to the result dicts."""
    index = {}

    def walk(node):
        if isinstance(node, dict):
            rid = node.get("result_id")
            if isinstance(rid, str) and rid.startswith("kpi:") and "unit" in node and (
                    rid not in index or ("coverage" in node and "coverage" not in index[rid])):
                index[rid] = node                     # the full result rather than a summary of it
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for envelope in envelopes:
        if envelope.get("ok") and envelope.get("tool_id"):
            index.setdefault(envelope["tool_id"], envelope)
            walk(envelope.get("result"))
    return index


def _without_unreliable_values(obj):
    """A copy in which every `value` beside a status other than ok is removed (rule 5)."""
    obj = copy.deepcopy(obj)

    def walk(node):
        if isinstance(node, dict):
            if node.get("status") in NOT_OK and "value" in node:
                node["value"] = None
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(obj)
    return obj


# ---------- verification ----------

def _all_items(answer):
    for section in SECTIONS:
        for position, item in enumerate(answer[section]):
            yield section, position, item


# ---------- number sources and label warnings (G1-b, G1-c) ----------

MAX_SOURCES_PER_NUMBER = 5
MAX_WARNINGS = 20
_PATH_STEP = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)|\[(\d+)\]")
# Extra names a metric is commonly called by (lower case). The catalogue names and ids are always included.
LABEL_ALIASES = {
    "net_realised_revenue": ("revenue", "net revenue", "realised revenue"),
    "aov": ("aov",), "ctr": ("ctr",), "cpc": ("cpc",), "cogs": ("cogs",), "opex": ("opex",),
    "attributed_cac": ("cac", "acquisition cost"),
    "cohort_return_rate": ("return rate",),
    "spend": ("spend",),
}
_LABELS = None


def _labels() -> dict:
    """KPI id -> the lower-case phrases that name it (catalogue name, id with spaces, aliases)."""
    global _LABELS
    if _LABELS is None:
        from analytics.tools import list_kpis
        _LABELS = {}
        for entry in list_kpis()["result"]["kpis"]:
            kpi = entry["kpi_id"]
            _LABELS[kpi] = {entry["name"].lower(), kpi.replace("_", " ")} | set(LABEL_ALIASES.get(kpi, ()))
    return _LABELS


def _number_sources(tokens) -> list:
    """For each number in an item: its text and the result fields it matched (result_id and path)."""
    return [{"text": t["text"], "sources": [{"result_id": m.get("result_id"), "path": m.get("path")}
                                            for m in (t.get("matches") or [])[:MAX_SOURCES_PER_NUMBER]]}
            for t in tokens]


def _walk(source, path):
    """The (last key, nearest enclosing kpi_id) along a check_grounding path, or None if it does not resolve."""
    node, key, kpi = source, None, source.get("kpi_id") if isinstance(source, dict) else None
    for name, index in _PATH_STEP.findall(path or ""):
        if name:
            if not isinstance(node, dict) or name not in node:
                return None
            node, key = node[name], name
        else:
            if not isinstance(node, list) or int(index) >= len(node):
                return None
            node = node[int(index)]
        if isinstance(node, dict) and isinstance(node.get("kpi_id"), str):
            kpi = node["kpi_id"]
    return key, kpi


def _expected_labels(match, sources) -> set:
    """The phrases that may name the field a number matched: the field's own metric when the field is a KPI (for
    example details.core_metrics.refunds -> refunds); otherwise the field name and its enclosing KPI (for example
    value or change of net_realised_revenue)."""
    labels = _labels()
    for source in sources:
        walked = _walk(source, match.get("path"))
        if walked is None:
            continue
        key, kpi = walked
        if key in labels:
            return set(labels[key])
        found = {key.replace("_", " ")} if key else set()
        return found | (set(labels.get(kpi, ())) if kpi else set())
    return set()


def _nearest_label(text: str, position: int):
    """The metric phrase that ends closest before `position` (the longest one when several end there)."""
    lowered, best = text[:position].lower(), None
    for phrases in _labels().values():
        for phrase in phrases:
            at = lowered.rfind(phrase)
            while at >= 0 and not _whole_word(lowered, at, len(phrase)):
                at = lowered.rfind(phrase, 0, at)
            if at >= 0:
                end = at + len(phrase)
                if best is None or end > best[0] or (end == best[0] and len(phrase) > len(best[1])):
                    best = (end, phrase)
    return best[1] if best else None


def _whole_word(text, start, length) -> bool:
    before = text[start - 1] if start > 0 else " "
    after = text[start + length] if start + length < len(text) else " "
    return not (before.isalnum() or after.isalnum())


def _label_warnings(text, tokens, sources, where) -> list:
    """G1-c, non-blocking: a number whose nearest preceding metric name is not a label of any field it matched."""
    out = []
    for token in tokens:
        matches = token.get("matches") or []
        span = token.get("span") or [None]
        if not matches or span[0] is None:
            continue
        found = _nearest_label(text, span[0])
        if found is None:
            continue
        expected = set().union(*(_expected_labels(m, sources) for m in matches))
        if expected and found not in expected:
            out.append({"code": "label_mismatch", **where, "number": token["text"], "label_found": found,
                        "expected": sorted(expected)})
    return out


def verify_answer(answer, envelopes, parse_problems=()) -> dict:
    """Run rules 1-6. Returns {"passed", "problems", "items", "cited_ids", "grounding", "warnings"}; warnings never
    affect "passed"."""
    problems = list(parse_problems)
    if answer is None:
        return {"passed": False, "problems": problems, "items": [], "cited_ids": [], "grounding": [], "warnings": []}
    index = index_results(envelopes)
    items, cited, grounding, warnings = [], [], [], []
    for section, position, item in _all_items(answer):
        where = {"section": section, "item": position}
        known = [c for c in item["citations"] if c in index]
        for unknown in (c for c in item["citations"] if c not in index):
            problems.append({"code": "unknown_citation", **where, "detail": unknown})
        if section == "observed" and not item["citations"]:
            problems.append({"code": "uncited_observation", **where, "detail": item["text"][:80]})
        sources = [index[c] for c in known]
        report = check_grounding(item["text"], sources)
        if report["unmatched"]:
            problems.append({"code": "unsupported_number", **where, "detail": report["unmatched"]})
        for unknown in report["unknown_citations"]:
            problems.append({"code": "unknown_citation", **where, "detail": unknown})
        reliable = check_grounding(item["text"], [_without_unreliable_values(s) for s in sources])
        weak = [t for t in reliable["unmatched"] if t not in report["unmatched"]]
        if weak:
            problems.append({"code": "unreliable_value", **where, "detail": weak})
        grounding.append({**where, "numbers": _number_sources(report["tokens"])})
        warnings += _label_warnings(item["text"], report["tokens"], sources, where)
        if section == "observed":
            causal = _CAUSAL.search(item["text"])
            if causal:
                problems.append({"code": "causal_claim_in_observed", **where, "detail": causal.group(0)})
        items.append({**where, "citations": known, "tokens": report["tokens"]})
        cited += [c for c in known if c not in cited]
    whole_text = "\n".join([item["text"] for _, _, item in _all_items(answer)] + answer["assumptions"])
    whole = check_grounding(whole_text, [index[c] for c in cited])
    for token in whole["unmatched"]:
        if not any(p["code"] == "unsupported_number" and token in p["detail"] for p in problems):
            problems.append({"code": "unsupported_number", "section": "answer", "detail": [token]})
    return {"passed": not problems, "problems": problems, "items": items, "cited_ids": cited,
            "grounding": grounding, "warnings": warnings[:MAX_WARNINGS]}


FEEDBACK = {
    "not_json": "Return exactly one JSON object with the keys observed, hypotheses, recommendations, assumptions.",
    "unknown_key": "Use only the keys observed, hypotheses, recommendations, assumptions.",
    "bad_shape": "Each item is {\"text\": ..., \"citations\": [...]}; assumptions is a list of text.",
    "too_long": "Shorten the item.",
    "no_observations": "Give at least one Observed item.",
    "unknown_citation": "Cite only tool_id or result_id values that appear in the tool results above.",
    "uncited_observation": "Every Observed item must cite the result(s) its facts come from.",
    "unsupported_number": "Every number must appear, with the same formatting rules, in the results cited by that "
                          "same item. Do not calculate new numbers; copy them from the cited results, or remove them.",
    "unreliable_value": "Do not state a value whose status is not ok (not mature, insufficient data, undefined, "
                        "incomplete period) as a fact; mention the status instead.",
    "causal_claim_in_observed": "Observed states facts only. Move explanations of causes to hypotheses.",
}


def feedback(report: dict) -> str:
    """The retry instruction for the model: what failed and how to fix it."""
    lines = ["Your answer failed verification. Fix these problems and return the corrected JSON only:"]
    for problem in report["problems"]:
        where = f"{problem.get('section', 'answer')}[{problem['item']}]" if "item" in problem else \
            problem.get("section", "answer")
        lines.append(f"- {where}: {problem['code']} ({problem.get('detail')}). {FEEDBACK.get(problem['code'], '')}")
    return "\n".join(lines)


# ---------- citations, notes, fallback, rendering ----------

def display(value, unit: str) -> str:
    """Values in the formats the grounding check accepts."""
    if value is None:
        return "-"
    if unit == "₹":
        return f"₹{value:,.2f}"
    if unit in ("fraction", "fractions"):
        return f"{value * 100:.1f}%"
    if unit in ("count", "list + count", "count / list"):
        return f"{int(value):,}"
    if unit == "days":
        return f"{int(value):,}" if float(value).is_integer() else f"{value:,.1f}"
    return f"{value:,.2f}"


def _filters_text(filters: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in sorted((filters or {}).items()))


def _kpi_results(envelopes):
    seen = set()
    for rid, obj in index_results(envelopes).items():
        if rid.startswith("kpi:") and rid not in seen:
            seen.add(rid)
            yield rid, obj


def citation_map(envelopes, cited_ids) -> dict:
    """For each cited ID, what it is (for the CLI now, and for result cards in the frontend later)."""
    index = index_results(envelopes)
    out = {}
    for cid in cited_ids:
        obj = index.get(cid)
        if obj is None:
            continue
        if cid.startswith("tool:"):
            out[cid] = {"type": "tool", "tool": obj["tool"], "request": obj["request"]}
        else:
            out[cid] = {"type": obj.get("result_type", "kpi"), "kpi_id": obj["kpi_id"], "name": obj.get("name"),
                        "period": (obj.get("period") or {}).get("label"), "filters": obj.get("filters") or {},
                        "status": obj.get("status"),
                        "value": display(obj.get("value"), obj["unit"]) if "value" in obj else None}
    return out


def data_notes(envelopes, cited_ids) -> list:
    """Statuses, coverage and labels of the cited results, written by code."""
    index = index_results(envelopes)
    sources = [index[c] for c in cited_ids if c in index]
    results = []
    for source in sources:
        if source.get("result_id", "").startswith("kpi:"):
            results.append(source)
        for rid, obj in _kpi_results([source] if "tool_id" in source else []):
            results.append(obj)
    notes = []

    def add(text):
        if text not in notes:
            notes.append(text)

    for result in results:
        label = f"{result.get('name') or result['kpi_id']} ({(result.get('period') or {}).get('label', '')})"
        if result.get("status") in NOT_OK:
            add(f"{label}: {result['status'].replace('_', ' ')}" + (f" ({result['reason']})" if result.get("reason")
                                                                    else ""))
        coverage = result.get("coverage") or {}
        for table, entry in (coverage.get("quarantined_excluded") or {}).items():
            if isinstance(entry, dict) and entry.get("records"):
                add(f"{table}: {entry['records']:,} quarantined records excluded from {label}")
        for key in ("undated_quarantined", "removed_exact_duplicates"):
            for table, entry in (coverage.get(key) or {}).items():
                count = entry.get("records") if isinstance(entry, dict) else entry
                if isinstance(count, int) and count:
                    add(f"{table}: {count:,} {key.replace('_', ' ')} records not counted")
        for note in coverage.get("notes") or []:
            add(str(note))
        for label_text in result.get("labels") or []:
            add(str(label_text))
    if len(notes) > MAX_NOTES:
        notes = notes[:MAX_NOTES] + [f"{len(notes) - MAX_NOTES} more notes in the cited results"]
    return notes


FALLBACK_WITH_VALUES = "The answer could not be verified, so only the values retrieved by the tools are shown."
FALLBACK_WITHOUT_VALUES = ("The answer could not be verified, and none of the retrieved results has a reliable "
                           "value to show. No figures are given.")


def fallback_answer(envelopes) -> dict:
    """Used after two failed verifications: the gathered values, formatted by code, with no model prose.

    Only KPI results with status "ok" and a value are shown. When there are none (only errors, rankings, series or
    results that are not mature, undefined or incomplete), Observed stays empty and the notice says so: nothing is
    invented to fill the section. A fallback with Observed items passes verify_answer; an empty one is a notice,
    not an answer, and is not passed through verify_answer."""
    observed = []
    for rid, result in _kpi_results(envelopes):
        if result.get("result_type") != "kpi" or result.get("status") != "ok" or result.get("value") is None:
            continue
        where = (result.get("period") or {}).get("label", "")
        filters = _filters_text(result.get("filters"))
        text = f"{result.get('name') or result['kpi_id']}, {where}{', ' + filters if filters else ''}: " \
               f"{display(result['value'], result['unit'])}"
        observed.append({"text": text, "citations": [rid]})
    notice = FALLBACK_WITH_VALUES if observed else FALLBACK_WITHOUT_VALUES
    return {"observed": observed, "hypotheses": [], "recommendations": [], "assumptions": [], "notice": notice}


def render_markdown(answer: dict, notes=(), status_line: str | None = None) -> str:
    lines = []
    if status_line:
        lines += [status_line, ""]
    if answer.get("notice"):
        lines += [answer["notice"], ""]
    if answer.get("assumptions"):
        lines += ["**Assumptions:** " + "; ".join(answer["assumptions"]), ""]
    for section, title in (("observed", "Observed"), ("hypotheses", "Hypotheses"),
                           ("recommendations", "Recommendations")):
        if answer.get(section):
            lines.append(f"**{title}**")
            for item in answer[section]:
                cites = f" [{', '.join(item['citations'])}]" if item.get("citations") else ""
                lines.append(f"- {item['text']}{cites}")
            lines.append("")
    if notes:
        lines.append("**Data notes**")
        lines += [f"- {note}" for note in notes]
    return "\n".join(lines).rstrip() + "\n"
