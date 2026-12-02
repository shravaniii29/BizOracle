"""Duplicates: exact vs conflicting, earliest primary, copies get nothing else, business isolation."""

import pandas as pd

from pipeline.quality.detect_keys import KeyTracker, composite_key
from tests.quality.test_detect_table import TINY, only, pairs, run


def test_exact_duplicate_points_to_the_first_record(tmp_path):
    findings, summary = run(tmp_path, add={"customers": [dict(TINY["customers"][1])]})
    f = only(findings, "GEN_DUPLICATE_EXACT")
    assert pairs(findings) == {("customers", "GEN_DUPLICATE_EXACT", 4, None)}
    assert int(f["related_source_row"].iloc[0]) == 2 and f["severity"].iloc[0] == "high"
    assert summary["datasets"]["customers"]["duplicates"] == {"exact": 1, "conflicting": 0}


def test_conflicting_duplicate_lists_differing_columns(tmp_path):
    conflict = dict(TINY["customers"][0], loyalty_tier="Silver", city="Pune")
    findings, summary = run(tmp_path, add={"customers": [conflict]})
    f = only(findings, "GEN_DUPLICATE_CONFLICT")
    assert pairs(findings) == {("customers", "GEN_DUPLICATE_CONFLICT", 4, None)}
    assert f["severity"].iloc[0] == "critical" and int(f["related_source_row"].iloc[0]) == 1
    assert "city, loyalty_tier" in f["description"].iloc[0]
    assert summary["datasets"]["customers"]["duplicates"] == {"exact": 0, "conflicting": 1}


def test_exact_and_conflicting_are_distinguished_in_one_table(tmp_path):
    findings, _ = run(tmp_path, add={"customers": [dict(TINY["customers"][0]),
                                                   dict(TINY["customers"][0], city="Pune")]})
    assert pairs(findings) == {("customers", "GEN_DUPLICATE_EXACT", 4, None),
                               ("customers", "GEN_DUPLICATE_CONFLICT", 5, None)}


def test_copies_receive_no_other_findings(tmp_path):
    # The copy has a bad city, missing loyalty tier and a future signup: none of that is reported for it.
    bad_copy = dict(TINY["customers"][1], city="Dilli", loyalty_tier="", signup_date="2027-01-01")
    findings, _ = run(tmp_path, add={"customers": [bad_copy]})
    assert pairs(findings) == {("customers", "GEN_DUPLICATE_CONFLICT", 4, None)}


def test_earliest_record_is_primary_even_if_later_one_looks_better(tmp_path):
    findings, _ = run(tmp_path, [("expenses", 0, "vendor", "")],
                      add={"expenses": [dict(TINY["expenses"][0])]})          # complete copy comes later
    assert pairs(findings) == {("expenses", "GEN_MISSING_REQUIRED", 1, "vendor"),
                               ("expenses", "GEN_DUPLICATE_CONFLICT", 9, None)}


def test_same_id_in_another_business_is_not_a_duplicate():
    chunk = pd.DataFrame({"source_row": [1, 2], "business_id": ["fashion_retail", "cafe"],
                          "customer_id": ["C000001", "C000001"], "city": ["Pune", "Pune"]})
    tracker = KeyTracker(["business_id", "customer_id"], ["business_id", "customer_id", "city"])
    is_copy, exact = tracker.update(chunk)
    assert not is_copy.any() and exact.empty


def test_records_with_missing_key_are_never_duplicates():
    chunk = pd.DataFrame({"source_row": [1, 2], "business_id": ["fashion_retail"] * 2,
                          "customer_id": ["", ""], "city": ["Pune", "Pune"]})
    tracker = KeyTracker(["business_id", "customer_id"], ["business_id", "customer_id", "city"])
    is_copy, _ = tracker.update(chunk)
    assert not is_copy.any()
    assert composite_key(chunk, ["business_id", "customer_id"]).isna().all()


def test_three_copies_across_chunks(tmp_path):
    copies = [dict(TINY["marketing"][0]) for _ in range(3)]
    findings, _ = run(tmp_path, add={"marketing": copies}, chunk_size=1)
    f = only(findings, "GEN_DUPLICATE_EXACT")
    assert f["source_row"].tolist() == [3, 4, 5] and set(f["related_source_row"].astype(int)) == {1}


# ---------- Fingerprint collisions (simulated deterministically) ----------

def _colliding(frame, content_columns):
    """Every record gets the same fingerprint, as if all of them collided."""
    return pd.Series(0, index=frame.index, dtype="uint64")


def test_fingerprint_match_is_only_a_candidate(tmp_path, monkeypatch):
    from pipeline.ingestion.raw_reader import iter_raw_chunks
    import pipeline.quality.detect_keys as K
    monkeypatch.setattr(K, "fingerprints", _colliding)
    path = tmp_path / "customers.csv"
    path.write_text("business_id,customer_id,city\n"
                    "fashion_retail,C000001,Pune\n"
                    "fashion_retail,C000001,Mumbai\n"      # same key and fingerprint, different content
                    "fashion_retail,C000001,Pune\n"        # truly identical
                    "fashion_retail,C000002,Pune\n", encoding="utf-8")
    tracker = KeyTracker(["business_id", "customer_id"], ["business_id", "customer_id", "city"])
    for chunk in iter_raw_chunks(path, 2):
        tracker.update(chunk)
    details = tracker.resolve(path, 2)
    assert details[["copy_row", "first_row", "differing"]].values.tolist() == [[2, 1, "city"], [3, 1, ""]]
    assert tracker.fingerprint_collisions == 1


def test_colliding_fingerprints_are_reported_as_conflicts(tmp_path, monkeypatch):
    import pipeline.quality.detect_keys as K
    monkeypatch.setattr(K, "fingerprints", _colliding)
    findings, summary = run(tmp_path, add={"customers": [dict(TINY["customers"][0], city="Pune"),
                                                         dict(TINY["customers"][1])]})
    assert pairs(findings) == {("customers", "GEN_DUPLICATE_CONFLICT", 4, None),
                               ("customers", "GEN_DUPLICATE_EXACT", 5, None)}
    assert "city" in only(findings, "GEN_DUPLICATE_CONFLICT")["description"].iloc[0]
    customers = summary["datasets"]["customers"]
    assert customers["duplicates"] == {"exact": 1, "conflicting": 1}
    assert any("fingerprint collision" in n for n in customers["notes"])


def test_resolve_releases_primary_text_after_its_last_copy(tmp_path):
    from pipeline.ingestion.raw_reader import iter_raw_chunks
    path = tmp_path / "t.csv"
    path.write_text("business_id,customer_id,city\n" + "".join(
        f"fashion_retail,C{i % 3:06d},Pune\n" for i in range(9)), encoding="utf-8")
    tracker = KeyTracker(["business_id", "customer_id"], ["business_id", "customer_id", "city"])
    for chunk in iter_raw_chunks(path, 4):
        tracker.update(chunk)
    details = tracker.resolve(path, 4)
    assert len(details) == 6 and (details["differing"] == "").all()
    assert details["first_row"].tolist() == [1, 2, 3, 1, 2, 3]
