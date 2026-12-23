"""Combine high-frequency Eddy *_Time_Series Parquet files into ISO-weekly Parquet files.

Usage:
    python lump_time_series.py --station Green_River
    python lump_time_series.py --all
    python lump_time_series.py --station Green_River --overwrite
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import polars as pl

_PIPELINE_DIR = Path(__file__).resolve().parent
if str(_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_DIR))

from station_registry import (  # noqa: E402
    DATA_DOWNLOADS_ROOT,
    LUMPED_ROOT,
    list_stations,
    load_station_metadata,
)

# Plausible global timestamp bounds to drop corrupted logger timestamps (e.g. 1922, 2045)
MIN_VALID_TS = datetime(2018, 1, 1)
MAX_VALID_TS = datetime(2027, 1, 1)
MIN_ROWS_PER_WEEK = 60  # drop stray weeks with < 60 samples (corrupted single-row timestamps)

CANONICAL_FLOAT_COLS = (
    "Ux",
    "Uy",
    "Uz",
    "T_SONIC",
    "diag_sonic",
    "CO2_density",
    "CO2_density_fast_tmpr",
    "H2O_density",
    "diag_irga",
    "T_SONIC_corr",
    "TA_1_1_1",
    "PA",
    "CO2_sig_strgth",
    "H2O_sig_strgth",
    "volt_KH20",
    "diag_kh20",
    "amb_press",
    "RH_1_1_1",
    "FW",
)


def _find_eddy_parquet_files(station_name: str) -> list[Path]:
    meta = load_station_metadata(station_name)
    station_dir = DATA_DOWNLOADS_ROOT / station_name
    files: list[Path] = []
    for sub in meta.eddy_dirs:
        d = station_dir / sub
        if d.is_dir():
            files.extend(sorted(d.rglob("*.parquet")))
    return files


def _scan_file_weeks(
    parquet_files: list[Path],
    min_ts: datetime,
    max_ts: datetime,
) -> tuple[dict[tuple[int, int], list[Path]], int, list[tuple[str, str]]]:
    """Pass 1: determine which ISO (year, week) buckets each file overlaps."""
    week_to_files: dict[tuple[int, int], list[Path]] = defaultdict(list)
    total_dropped_ts = 0
    bad_files: list[tuple[str, str]] = []

    for idx, f in enumerate(parquet_files, 1):
        try:
            lf = pl.scan_parquet(f)
            schema = lf.collect_schema()
            if "TIMESTAMP" not in schema:
                bad_files.append((f.name, "missing TIMESTAMP column"))
                continue

            ts_expr = pl.col("TIMESTAMP").cast(pl.Datetime("us"))
            valid_mask = ts_expr.is_not_null() & ts_expr.is_between(min_ts, max_ts)

            n_bad = (
                lf.select(valid_mask.not_().sum().alias("n_bad"))
                .collect()["n_bad"][0]
            )
            total_dropped_ts += int(n_bad or 0)

            weeks_df = (
                lf.select(ts_expr.alias("ts"))
                .filter(pl.col("ts").is_not_null() & pl.col("ts").is_between(min_ts, max_ts))
                .select(
                    pl.col("ts").dt.iso_year().alias("iy"),
                    pl.col("ts").dt.week().alias("iw"),
                )
                .unique()
                .collect()
            )
            for iy, iw in weeks_df.iter_rows():
                week_to_files[(int(iy), int(iw))].append(f)

        except Exception as exc:
            bad_files.append((f.name, str(exc)))

        if idx % 100 == 0 or idx == len(parquet_files):
            print(f"  [scan] {idx}/{len(parquet_files)} files scanned...")

    return week_to_files, total_dropped_ts, bad_files


def _harmonize_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Ensure consistent TIMESTAMP (us), Int64 RECORD, and Float32 sensor columns."""
    exprs: list[pl.Expr] = [pl.col("TIMESTAMP").cast(pl.Datetime("us"))]
    for col in df.columns:
        if col == "TIMESTAMP":
            continue
        if col == "RECORD":
            exprs.append(pl.col(col).cast(pl.Int64, strict=False))
        elif col in CANONICAL_FLOAT_COLS:
            exprs.append(pl.col(col).cast(pl.Float32, strict=False))
        else:
            exprs.append(pl.col(col))
    return df.select(exprs)


def _estimate_fs(df: pl.DataFrame) -> float:
    if len(df) < 10:
        return float("nan")
    dt_us = df[:20_000]["TIMESTAMP"].diff().dt.total_microseconds().drop_nulls()
    dt_pos = dt_us.filter(dt_us > 0)
    if len(dt_pos) == 0:
        return float("nan")
    med = float(dt_pos.median())
    return round(1_000_000.0 / med, 2) if med > 0 else float("nan")


def lump_station(
    station_name: str,
    output_root: Path = LUMPED_ROOT,
    overwrite: bool = False,
) -> Path:
    """Lump all Eddy high-frequency Parquet files for a station into ISO-weekly Parquets."""
    meta = load_station_metadata(station_name)
    files = _find_eddy_parquet_files(station_name)
    if not files:
        raise FileNotFoundError(f"No Eddy Parquet files found for station {station_name}")

    out_dir = output_root / station_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use station install date minus 1 year as lower bound if known, else MIN_VALID_TS
    min_ts = MIN_VALID_TS
    if meta.install_date is not None:
        candidate = datetime(max(2018, meta.install_date.year - 1), 1, 1)
        min_ts = max(MIN_VALID_TS, candidate)

    print(f"\n=== Lumping {station_name} ({meta.site_id}) ===")
    print(f"  Eddy dirs: {meta.eddy_dirs}")
    print(f"  Input files: {len(files)}")
    print(f"  Valid timestamp window: {min_ts:%Y-%m-%d} to {MAX_VALID_TS:%Y-%m-%d}")

    week_to_files, dropped_ts, bad_files = _scan_file_weeks(files, min_ts, MAX_VALID_TS)
    sorted_weeks = sorted(week_to_files.keys())
    print(
        f"  Found {len(sorted_weeks)} ISO weeks | "
        f"Dropped out-of-range timestamps: {dropped_ts:,} | Bad files: {len(bad_files)}"
    )

    manifest_rows: list[dict[str, object]] = []
    skipped_tiny_weeks = 0

    for idx, (iy, iw) in enumerate(sorted_weeks, 1):
        out_file = out_dir / f"{station_name}_{iy}_W{iw:02d}.parquet"
        src_files = week_to_files[(iy, iw)]

        if out_file.exists() and not overwrite:
            lf_existing = pl.scan_parquet(out_file)
            stats = lf_existing.select(
                pl.len().alias("n"),
                pl.col("TIMESTAMP").min().alias("t0"),
                pl.col("TIMESTAMP").max().alias("t1"),
            ).collect()
            n_rows = int(stats["n"][0])
            t0 = stats["t0"][0]
            t1 = stats["t1"][0]
            fs_est = _estimate_fs(lf_existing.head(20_000).collect())
            manifest_rows.append(
                {
                    "station": station_name,
                    "site_id": meta.site_id,
                    "iso_year": iy,
                    "iso_week": iw,
                    "filename": out_file.name,
                    "rows": n_rows,
                    "start_ts": t0,
                    "end_ts": t1,
                    "est_hz": fs_est,
                    "size_mb": round(out_file.stat().st_size / (1024 * 1024), 2),
                    "source_files": len(src_files),
                    "duplicates_removed": -1,
                }
            )
            print(f"  [{idx}/{len(sorted_weeks)}] {out_file.name} (exists, skipped)")
            continue

        parts: list[pl.DataFrame] = []
        for sf in src_files:
            lf = pl.scan_parquet(sf)
            ts_expr = pl.col("TIMESTAMP").cast(pl.Datetime("us"))
            part = (
                lf.with_columns(ts_expr.alias("TIMESTAMP"))
                .filter(
                    pl.col("TIMESTAMP").is_not_null()
                    & pl.col("TIMESTAMP").is_between(min_ts, MAX_VALID_TS)
                    & (pl.col("TIMESTAMP").dt.iso_year() == iy)
                    & (pl.col("TIMESTAMP").dt.week() == iw)
                )
                .collect()
            )
            if len(part) > 0:
                parts.append(_harmonize_frame(part))

        if not parts:
            continue

        combined = pl.concat(parts, how="diagonal_relaxed")
        raw_count = len(combined)
        if raw_count < MIN_ROWS_PER_WEEK:
            skipped_tiny_weeks += 1
            print(
                f"  [{idx}/{len(sorted_weeks)}] {iy}-W{iw:02d}: "
                f"only {raw_count} rows (< {MIN_ROWS_PER_WEEK}), skipped as stray timestamps"
            )
            continue

        combined = (
            combined.sort("TIMESTAMP")
            .unique(subset=["TIMESTAMP"], keep="last", maintain_order=True)
        )
        dedup_count = len(combined)
        dups_removed = raw_count - dedup_count

        combined.write_parquet(out_file, compression="zstd")
        size_mb = round(out_file.stat().st_size / (1024 * 1024), 2)
        fs_est = _estimate_fs(combined)
        t0 = combined["TIMESTAMP"][0]
        t1 = combined["TIMESTAMP"][-1]

        manifest_rows.append(
            {
                "station": station_name,
                "site_id": meta.site_id,
                "iso_year": iy,
                "iso_week": iw,
                "filename": out_file.name,
                "rows": dedup_count,
                "start_ts": t0,
                "end_ts": t1,
                "est_hz": fs_est,
                "size_mb": size_mb,
                "source_files": len(src_files),
                "duplicates_removed": dups_removed,
            }
        )
        print(
            f"  [{idx}/{len(sorted_weeks)}] {out_file.name}: "
            f"{dedup_count:,} rows ({size_mb:.1f} MB, {fs_est} Hz, -{dups_removed:,} dups)"
        )

    manifest_path = out_dir / "manifest.csv"
    if overwrite:
        valid_names = {row["filename"] for row in manifest_rows}
        for existing_pq in out_dir.glob(f"{station_name}_*_W*.parquet"):
            if existing_pq.name not in valid_names:
                existing_pq.unlink()
                print(f"  [cleanup] removed stale orphan weekly file {existing_pq.name}")
    if manifest_rows:
        with manifest_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

    print(
        f"Done {station_name}: wrote {len(manifest_rows)} weekly files "
        f"(skipped {skipped_tiny_weeks} tiny stray weeks). Manifest: {manifest_path}"
    )
    return manifest_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Lump Eddy Parquet files into ISO weeks.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--station", nargs="+", help="One or more station folder names.")
    group.add_argument("--all", action="store_true", help="Process all registered stations.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing weekly files.")
    args = parser.parse_args()

    stations = list_stations() if args.all else args.station
    for st in stations:
        lump_station(st, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
