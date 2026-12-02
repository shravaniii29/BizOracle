"""Every injected data quality issue is real, visible in the raw files and counted exactly.

This proves the ground truth is complete: evaluation in later stages can trust
that it knows exactly what the pipeline should find.
"""

import re

ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _issues(truth, issue_type, table=None):
    return [i for i in truth["dq_issues"]
            if i["type"] == issue_type and (table is None or i["table"] == table)]


def _dedup(raw, table):
    return raw[table].drop_duplicates()


def test_duplicates_add_exactly_the_recorded_rows(raw, clean, truth):
    for issue in _issues(truth, "duplicate_record"):
        table = issue["table"]
        assert len(raw[table]) - len(clean[table]) == issue["details"]["extra_rows"] == issue["count"]
        assert len(_dedup(raw, table)) == len(clean[table])


def test_missing_values_match_records(raw, truth, keys):
    for issue in _issues(truth, "missing_value"):
        table = _dedup(raw, issue["table"])
        key = keys[issue["table"]]
        empty = table[table[issue["column"]] == ""][key]
        assert sorted(empty) == sorted(issue["record_keys"]), issue["issue_id"]


def test_date_format_issues_match_records(raw, truth, keys):
    for issue in _issues(truth, "format_inconsistency"):
        if "formats_used" not in issue["details"]:
            continue
        table = _dedup(raw, issue["table"])
        key = keys[issue["table"]]
        non_iso = table[~table[issue["column"]].str.match(ISO_DATE)][key]
        assert sorted(non_iso) == sorted(issue["record_keys"]), issue["issue_id"]


def test_currency_text_issues_match_records(raw, truth, keys):
    for issue in _issues(truth, "format_inconsistency"):
        if "template" not in issue["details"]:
            continue
        table = _dedup(raw, issue["table"])
        key = keys[issue["table"]]
        textual = table[table[issue["column"]].str.contains(r"[^\d.\-]", regex=True)][key]
        assert sorted(textual) == sorted(issue["record_keys"]), issue["issue_id"]


def test_category_variants_match_records(raw, clean, truth, keys):
    for issue in _issues(truth, "category_inconsistency"):
        table = _dedup(raw, issue["table"])
        key = keys[issue["table"]]
        canonical = set(clean[issue["table"]][issue["column"]].astype(str))
        changed = table[~table[issue["column"]].isin(canonical) & (table[issue["column"]] != "")][key]
        assert sorted(changed) == sorted(issue["record_keys"]), issue["issue_id"]


def test_orphan_returns_match_records(raw, truth):
    (issue,) = _issues(truth, "orphan_reference")
    returns = _dedup(raw, "returns")
    orphan_rows = returns[~returns["sale_id"].isin(raw["sales"]["sale_id"])]
    assert sorted(orphan_rows["return_id"]) == sorted(issue["record_keys"])
    # Orphans look like real ids, so only a reference check can detect them.
    real_format = raw["sales"]["sale_id"].str.fullmatch(r"S\d{7}")
    assert real_format.all()
    assert orphan_rows["sale_id"].str.fullmatch(r"S\d{7}").all()


def test_negative_and_outlier_values_are_present(raw, truth):
    sales = _dedup(raw, "sales").set_index("sale_id")
    for issue in _issues(truth, "invalid_value", "sales"):
        values = sales.loc[issue["record_keys"], issue["column"]].astype(float)
        assert (values < 0).all()
    for issue in _issues(truth, "outlier", "sales"):
        values = sales.loc[issue["record_keys"], issue["column"]].astype(float)
        assert (values >= 50).all(), issue["issue_id"]


def test_issues_never_touch_business_id(truth):
    assert all(issue["column"] != "business_id" for issue in truth["dq_issues"])


def test_every_issue_type_is_represented(truth):
    expected = {"missing_value", "format_inconsistency", "category_inconsistency", "outlier",
                "invalid_value", "orphan_reference", "duplicate_record"}
    assert set(truth["dq_issue_summary"]) == expected
    assert all(issue["count"] > 0 for issue in truth["dq_issues"])
