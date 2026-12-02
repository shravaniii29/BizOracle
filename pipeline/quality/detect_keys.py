"""Duplicate detection, streamed chunk by chunk.

The primary record for a key (business_id + key columns) is the one with the
earliest source_row. Every later record with the same key is a copy:
- GEN_DUPLICATE_EXACT    identical content to the primary record
- GEN_DUPLICATE_CONFLICT same key, different content (differing columns listed)
Copies receive only the duplicate finding; no other rule is applied to them.

Classification is by content, never by fingerprint alone
    While streaming, a copy whose 64-bit content fingerprint equals the primary's is only
    a CANDIDATE exact duplicate. At the end of the table, resolve() makes one pass over the
    raw file and compares the original text of every content column of each copy with its
    primary record. Identical -> exact; any difference -> conflicting (a fingerprint
    collision is counted and reported as a note). A fingerprint mismatch always means the
    content differs, because equal text always produces an equal fingerprint.

Memory: one entry per distinct key (key text -> first source_row and fingerprint) plus one
small entry per copy; these grow with the data and are released when the table is finished.
During resolve(), the text of a primary record is held only from its own row until its last
copy has been compared, so at most the primaries with copies still ahead are held.
"""

import pandas as pd

from pipeline.ingestion.raw_reader import SOURCE_ROW, iter_raw_chunks

KEY_SEPARATOR = "\x1f"


def composite_key(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """business_id + key columns joined; missing (None) when any part is blank."""
    parts = [frame[c].astype(str) for c in columns]
    joined = parts[0].str.cat(parts[1:], sep=KEY_SEPARATOR) if len(parts) > 1 else parts[0]
    blank = pd.concat([p.str.strip() == "" for p in parts], axis=1).any(axis=1)
    # Built explicitly: Series.where(..., None) can turn None into NaN (pandas 3).
    return pd.Series([None if b else k for k, b in zip(joined, blank)], index=frame.index, dtype=object)


def fingerprints(frame: pd.DataFrame, content_columns: list[str]) -> pd.Series:
    return pd.util.hash_pandas_object(frame[content_columns].astype(str), index=False)


class KeyTracker:
    def __init__(self, key_columns: list[str], content_columns: list[str]):
        self.key_columns = key_columns
        self.content_columns = content_columns
        self._first: dict[str, tuple[int, int]] = {}
        # (copy_row, first_row, key, fingerprints_match), in source_row order
        self.copies: list[tuple[int, int, str, bool]] = []
        self.fingerprint_collisions = 0

    def update(self, chunk: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
        """Return (is_copy mask, candidate exact copies with first_source_row).

        Candidates are NOT yet classified: resolve() confirms them against the raw content.
        """
        keys = composite_key(chunk, self.key_columns)
        prints = fingerprints(chunk, self.content_columns)
        is_copy = pd.Series(False, index=chunk.index)
        cand_rows, cand_first = [], []
        for idx, key, fp, row in zip(chunk.index, keys, prints, chunk[SOURCE_ROW]):
            if key is None or key != key:          # no complete key: never a duplicate
                continue
            seen = self._first.get(key)
            if seen is None:
                self._first[key] = (int(row), int(fp))
                continue
            is_copy[idx] = True
            match = seen[1] == int(fp)
            self.copies.append((int(row), seen[0], key, match))
            if match:
                cand_rows.append(idx)
                cand_first.append(seen[0])
        candidates = chunk.loc[cand_rows].assign(first_source_row=cand_first)
        return is_copy, candidates

    def resolve(self, path, chunk_size: int) -> pd.DataFrame:
        """Classify every copy by comparing its original text with its primary record.

        One pass over the raw file. Returns copy_row, first_row, key, differing ("" when the
        content is identical, i.e. an exact duplicate), in copy_row order.
        """
        columns = ["copy_row", "first_row", "key", "differing"]
        if not self.copies:
            return pd.DataFrame(columns=columns)
        by_copy = {c[0]: c for c in self.copies}
        pending: dict[int, int] = {}
        for c in self.copies:
            pending[c[1]] = pending.get(c[1], 0) + 1
        held: dict[int, tuple] = {}
        results = {}
        cols = self.content_columns
        involved = set(pending) | set(by_copy)     # built once; rows no longer pending are skipped below
        last = max(involved)
        for chunk in iter_raw_chunks(path, chunk_size):
            wanted = chunk[chunk[SOURCE_ROW].isin(involved)]
            for values in wanted[[SOURCE_ROW] + cols].itertuples(index=False, name=None):
                row, content = int(values[0]), values[1:]
                if row in pending:                 # a primary with copies still to compare
                    held[row] = content
                copy = by_copy.get(row)
                if copy is None:
                    continue
                first = held.get(copy[1])          # first_row < copy_row, so already held
                if first is None:
                    raise RuntimeError(f"duplicate verification could not re-read source_row {copy[1]}")
                differing = ", ".join(c for c, a, b in zip(cols, content, first) if a != b)
                if copy[3] and differing:
                    self.fingerprint_collisions += 1
                results[row] = (row, copy[1], copy[2], differing)
                pending[copy[1]] -= 1
                if pending[copy[1]] == 0:          # last copy compared: release the primary's text
                    del pending[copy[1]], held[copy[1]]
            if int(chunk[SOURCE_ROW].iloc[-1]) >= last:
                break
        missing = [c[0] for c in self.copies if c[0] not in results]
        if missing:
            raise RuntimeError(f"duplicate verification could not re-read source_rows {missing[:5]}")
        return pd.DataFrame([results[c[0]] for c in self.copies], columns=columns)
