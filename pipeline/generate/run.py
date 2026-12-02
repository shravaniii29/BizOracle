"""Generate a business's raw datasets, samples and ground truth.

Usage (from the project root):
    python -m pipeline.generate.run --business fashion_retail
    python -m pipeline.generate.run --business fashion_retail --seed 7 --scale 0.2 --overwrite

Existing raw files are never replaced unless --overwrite is given.
"""

import argparse
import hashlib
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.businesses import get_business
from core.paths import DATA_DIR, raw_dir, samples_dir
from pipeline.generate.config import get_config
from pipeline.generate.engine import SimulationResult, simulate
from pipeline.generate.ground_truth import (
    build_ground_truth,
    ground_truth_path,
    measure_effects,
    write_ground_truth,
)
from pipeline.generate.inject_issues import inject_issues, to_csv_ready

SAMPLE_ROWS = 200
CSV_CHUNK_ROWS = 50_000


@dataclass
class GenerationResult:
    raw_files: dict[str, Path]
    sample_files: dict[str, Path]
    ground_truth_file: Path
    ground_truth: dict
    simulation: SimulationResult       # clean tables + lost-sales diagnostics (not written to raw)
    seconds: float

    @property
    def clean_tables(self) -> dict:
        return self.simulation.tables


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(df, path: Path) -> None:
    to_csv_ready(df).to_csv(path, index=False, float_format="%.2f", lineterminator="\n",
                            encoding="utf-8", chunksize=CSV_CHUNK_ROWS)


def generate(business_id: str, seed: int | None = None, scale: float = 1.0,
             data_dir: Path = DATA_DIR, overwrite: bool = False,
             write_samples: bool = True, counterfactual: bool = True) -> GenerationResult:
    started = time.perf_counter()
    business = get_business(business_id)
    config = get_config(business_id)
    seed = config.default_seed if seed is None else seed

    raw_path = raw_dir(business_id, data_dir)
    truth_path = ground_truth_path(business_id, data_dir)
    existing = list(raw_path.glob("*.csv")) + ([truth_path] if truth_path.exists() else [])
    if existing and not overwrite:
        raise FileExistsError(
            f"Raw data already exists for '{business_id}' ({len(existing)} files, e.g. {existing[0]}). "
            "Use --overwrite to regenerate it."
        )

    actual = simulate(config, business, seed, scale, apply_anomalies=True)
    baseline = simulate(config, business, seed, scale, apply_anomalies=False) if counterfactual else None
    effects = measure_effects(config, actual, baseline)

    messy, issues = inject_issues(actual.tables, config.issues, np.random.default_rng([seed, 1001]))

    raw_path.mkdir(parents=True, exist_ok=True)
    raw_files, raw_info = {}, {}
    for name, df in messy.items():
        path = raw_path / f"{name}.csv"
        _write_csv(df, path)
        raw_files[name] = path
        raw_info[f"{name}.csv"] = {"rows": len(df), "bytes": path.stat().st_size, "sha256": _sha256(path)}

    sample_files = {}
    if write_samples:
        sample_path = samples_dir(business_id, data_dir)
        sample_path.mkdir(parents=True, exist_ok=True)
        for name, df in messy.items():
            path = sample_path / f"{name}_sample.csv"
            _write_csv(df.head(SAMPLE_ROWS), path)
            sample_files[name] = path

    truth = build_ground_truth(config, business, seed, scale, raw_info, issues, effects)
    write_ground_truth(truth, truth_path)

    return GenerationResult(raw_files, sample_files, truth_path, truth, actual,
                            time.perf_counter() - started)


def _print_summary(result: GenerationResult) -> None:
    truth = result.ground_truth
    print(f"\nBizOracle generator {truth['generator_version']} - {truth['business_id']} "
          f"(seed {truth['seed']}, scale {truth['scale']})")
    print(f"Period {truth['date_range']['start']} to {truth['date_range']['end']}, "
          f"currency {truth['currency']}\n")
    print(f"{'file':<16}{'rows':>10}{'MB':>8}")
    total = 0
    for name, info in truth["raw_files"].items():
        total += info["bytes"]
        print(f"{name:<16}{info['rows']:>10,}{info['bytes'] / 1e6:>8.2f}")
    print(f"{'total':<16}{'':>10}{total / 1e6:>8.2f}\n")

    print("Data quality issues injected:")
    for issue_type, count in truth["dq_issue_summary"].items():
        print(f"  {issue_type:<24}{count:>6,}")

    overall = truth["business_effects"]["overall"]
    metric = overall["primary_revenue_metric"]
    base, comp = overall["baseline"], overall["comparison"]
    periods = truth["measurement_periods"]
    print(f"\nRevenue, baseline {periods['baseline'][0]}..{periods['baseline'][1]} "
          f"vs comparison {periods['comparison'][0]}..{periods['comparison'][1]}:")
    for name in ("gross_sales", "net_sales", "refunds", "net_realised_revenue"):
        print(f"  {name:<22}{base[name]:>18,.2f}{comp[name]:>18,.2f}")
    print(f"  {metric} change: {overall[metric + '_change_pct']}%")
    if metric + "_impact_vs_counterfactual_pct" in overall:
        print(f"  {metric} vs no-anomaly counterfactual: {overall[metric + '_impact_vs_counterfactual_pct']}%")
    for anomaly in truth["business_effects"]["anomalies"]:
        print(f"  {anomaly['anomaly_id']} {anomaly['title']}")
    print(f"\nRaw files:    {next(iter(result.raw_files.values())).parent}")
    if result.sample_files:
        print(f"Samples:      {next(iter(result.sample_files.values())).parent}")
    print(f"Ground truth: {result.ground_truth_file}")
    print(f"Finished in {result.seconds:.1f} s")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic BizOracle business data.")
    parser.add_argument("--business", required=True, help="business_id, e.g. fashion_retail")
    parser.add_argument("--seed", type=int, default=None, help="random seed (default from config)")
    parser.add_argument("--scale", type=float, default=1.0, help="volume multiplier (1.0 = about 20 MB)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="root data folder")
    parser.add_argument("--overwrite", action="store_true", help="replace existing raw data and ground truth")
    parser.add_argument("--no-samples", action="store_true", help="do not write data/samples files")
    parser.add_argument("--no-counterfactual", action="store_true",
                        help="skip the no-anomaly comparison run (faster, less ground-truth detail)")
    args = parser.parse_args(argv)
    try:
        result = generate(args.business, args.seed, args.scale, args.data_dir, args.overwrite,
                          not args.no_samples, not args.no_counterfactual)
    except (FileExistsError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    _print_summary(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
