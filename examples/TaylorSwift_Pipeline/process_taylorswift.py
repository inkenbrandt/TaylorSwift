"""Run the full TaylorSwift spectral & flux workflow on weekly lumped Parquet files.

Workflow per weekly file:
  1. Load weekly Parquet, infer sampling frequency (e.g. 10 Hz or 20 Hz)
  2. Configure SiteConfig & InstrumentConfig from J:\\FLUX\\database metadata
  3. tswift.process_file()               -> 30-min FFT spectra/cospectra + VM97 screening
  4. tswift.enrich_results_with_means()  -> mean CO2, H2O, PA for WPL
  5. tswift.apply_spectral_corrections() -> Massman high/low-freq + WPL corrections
  6. tswift.run_qc()                     -> inertial-subrange slopes + u* filter
  7. Export combined fluxes Parquet/CSV, spectra Parquet, summary JSON, and diagnostic plots.

Usage:
    python process_taylorswift.py --station Green_River
    python process_taylorswift.py --all
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

import TaylorSwift as tswift
from TaylorSwift.despike import mad_outliers, rolling_sigma_filter
from TaylorSwift.plotting import (
    plot_cospectra,
    plot_ogive,
    plot_spectra,
    plot_summary_timeseries,
)

from examples.TaylorSwift_Pipeline.station_registry import (
    LUMPED_ROOT,
    RESULTS_ROOT,
    list_stations,
    load_station_metadata,
)


def _infer_sampling_freq(df: pl.DataFrame) -> float:
    dt_us = df[:20_000]["TIMESTAMP"].diff().dt.total_microseconds().drop_nulls()
    dt_pos = dt_us.filter(dt_us > 0)
    if len(dt_pos) == 0:
        return 10.0
    med = float(dt_pos.median())
    fs = 1_000_000.0 / med if med > 0 else 10.0
    # Snap near standard eddy-covariance acquisition rates (10 Hz, 20 Hz)
    for std_fs in (10.0, 20.0, 5.0):
        if abs(fs - std_fs) / std_fs < 0.05:
            return std_fs
    return round(fs, 2)


def _safe_results_to_dataframe(results: list[tswift.SpectralResult]) -> pl.DataFrame:
    """Convert SpectralResults to Polars DataFrame safely when >100 intervals have sparse QC flags.

    Workaround for TaylorSwift.results.results_to_dataframe using Polars' default
    infer_schema_length=100, which fails if a QC flag is None in the first 100 rows
    and non-null later.
    """
    if len(results) <= 50:
        return tswift.results_to_dataframe(results)
    chunks = [
        tswift.results_to_dataframe(results[i : i + 50])
        for i in range(0, len(results), 50)
    ]
    # Drop all-null columns from individual chunks before diagonal_relaxed concat
    # so Null-typed chunks never conflict with typed chunks.
    cleaned = []
    for ch in chunks:
        non_null_cols = [c for c, dt in ch.schema.items() if dt != pl.Null]
        cleaned.append(ch.select(non_null_cols))
    return pl.concat(cleaned, how="diagonal_relaxed")


_SONIC_COLS = ("Ux", "Uy", "Uz", "T_SONIC")
_IRGA_COLS = ("CO2_density", "H2O_density")
_ALL_FLUX_CHANNELS = _SONIC_COLS + _IRGA_COLS


def apply_raw_spike_filter(
    df: pl.DataFrame,
    mode: str = "ukde_hourly",
    sigma: float = 5.0,
    period: str = "30s",
    min_sig_strgth: float | None = 0.7,
    ukde_prob_threshold: float = 1e-4,
    ukde_max_iter: int = 3,
    ukde_bulk_iqr: float = 4.0,
    averaging_period_min: float = 60.0,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """High-frequency spike, diagnostic-flag & signal-strength filter before process_file().

    Modes:
      - 'none': return df unchanged
      - 'ukde_hourly': mask diag_sonic/diag_irga, sentinels & low IRGA signal strength,
        then run TaylorSwift.despike_dataframe (Metzger et al. 2012 UKDE) per averaging
        block so diurnal drift does not widen the KDE (fast & preserves turbulence gusts)
      - 'ukde': same masking + whole-file TaylorSwift.despike_dataframe
      - 'diag_and_sigma': same masking + TaylorSwift.despike.rolling_sigma_filter
    """
    stats: dict[str, int] = {"diag_masked": 0, "sig_masked": 0, "spikes_masked": 0}
    if mode == "none" or len(df) == 0:
        return df, stats

    # 1. Mask missing sentinels (-999, -9999), non-zero diagnostic flags, and low IRGA signal strength
    exprs: list[pl.Expr] = []
    for col in _ALL_FLUX_CHANNELS:
        if col not in df.columns:
            continue
        diag_bad = pl.col(col).is_in([-9999.0, -999.0])
        sig_bad = pl.lit(False)
        if col in _SONIC_COLS and "diag_sonic" in df.columns:
            diag_bad = diag_bad | (pl.col("diag_sonic").fill_null(0.0) != 0.0)
        if col in _IRGA_COLS:
            if "diag_irga" in df.columns:
                diag_bad = diag_bad | (pl.col("diag_irga").fill_null(0.0) != 0.0)
            if min_sig_strgth is not None:
                sig_col = "CO2_sig_strgth" if col == "CO2_density" else "H2O_sig_strgth"
                if sig_col in df.columns:
                    sig_bad = pl.col(sig_col).fill_null(1.0) < min_sig_strgth
        stats["diag_masked"] += int(df.select(diag_bad.sum()).item() or 0)
        stats["sig_masked"] += int(df.select((sig_bad & ~diag_bad).sum()).item() or 0)
        bad = diag_bad | sig_bad
        # Use Polars null (not IEEE NaN) so rolling aggregations never poison windows
        exprs.append(
            pl.when(bad).then(None).otherwise(pl.col(col).fill_nan(None)).alias(col)
        )
    if exprs:
        df = df.with_columns(exprs)

    # 2. High-frequency spike detection & repair
    cols = [c for c in _ALL_FLUX_CHANNELS if c in df.columns]
    if mode == "ukde_hourly":
        trunc_str = f"{int(round(averaging_period_min))}m"
        parts: list[pl.DataFrame] = []
        for _, grp in df.group_by(pl.col("TIMESTAMP").dt.truncate(trunc_str), maintain_order=True):
            if len(grp) < 20:
                parts.append(grp)
                continue
            orig_arrays = {c: grp[c].cast(pl.Float64).to_numpy() for c in cols}
            cleaned = tswift.despike_dataframe(
                grp,
                columns=cols,
                prob_threshold=ukde_prob_threshold,
                max_iter=ukde_max_iter,
                bulk_iqr=ukde_bulk_iqr,
                verbose=False,
            )
            for c in cols:
                a0 = orig_arrays[c]
                a1 = cleaned[c].cast(pl.Float64).to_numpy()
                fin = np.isfinite(a0)
                stats["spikes_masked"] += int((fin & (~np.isfinite(a1) | (a0 != a1))).sum())
            parts.append(cleaned)
        df = pl.concat(parts, how="vertical_relaxed") if parts else df
    elif mode == "ukde":
        orig_arrays = {c: df[c].cast(pl.Float64).to_numpy() for c in cols}
        df = tswift.despike_dataframe(
            df,
            columns=cols,
            prob_threshold=ukde_prob_threshold,
            max_iter=ukde_max_iter,
            bulk_iqr=ukde_bulk_iqr,
            verbose=False,
        )
        for c in cols:
            a0 = orig_arrays[c]
            a1 = df[c].cast(pl.Float64).to_numpy()
            fin = np.isfinite(a0)
            stats["spikes_masked"] += int((fin & (~np.isfinite(a1) | (a0 != a1))).sum())
    elif mode == "diag_and_sigma":
        for col in cols:
            before_nulls = int(
                df.select((pl.col(col).is_null() | pl.col(col).is_nan()).sum()).item() or 0
            )
            df = rolling_sigma_filter(
                df,
                value_col=col,
                time_col="TIMESTAMP",
                period=period,
                sigma=sigma,
                output_col=col,
                keep_stats=False,
                ensure_datetime=False,
            )
            after_nulls = int(
                df.select((pl.col(col).is_null() | pl.col(col).is_nan()).sum()).item() or 0
            )
            stats["spikes_masked"] += max(0, after_nulls - before_nulls)
    else:
        raise ValueError(
            f"Unknown raw_spike_filter mode '{mode}'. "
            "Use 'none', 'ukde_hourly', 'ukde', or 'diag_and_sigma'."
        )

    return df, stats


def apply_flux_level_spike_filter(
    flux_df: pl.DataFrame,
    mad_threshold: float = 5.0,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Higher-level spike filter on interval fluxes using TaylorSwift.despike.mad_outliers.

    Adds boolean flag columns (`spike_H`, `spike_Fc`, `spike_Fe`, `any_flux_spike`)
    and despiked value columns (`H_corrected_despiked`, `wpl_Fc_despiked`, `wpl_Fe_despiked`)
    without overwriting the original values.
    """
    targets = [
        ("H_corrected", "spike_H"),
        ("wpl_Fc", "spike_Fc"),
        ("wpl_Fe", "spike_Fe"),
    ]
    spike_counts: dict[str, int] = {}
    new_cols: list[pl.Series] = []
    any_mask = np.zeros(len(flux_df), dtype=bool)

    for col, flag_name in targets:
        if col not in flux_df.columns:
            continue
        arr = flux_df[col].to_numpy().astype(np.float64, copy=True)
        finite = np.isfinite(arr)
        mask = np.zeros(len(arr), dtype=bool)
        if finite.sum() >= 10:
            mask[finite] = mad_outliers(arr[finite], threshold=mad_threshold)
        spike_counts[flag_name] = int(mask.sum())
        any_mask |= mask
        despiked = np.where(mask, np.nan, arr)
        new_cols.append(pl.Series(flag_name, mask))
        new_cols.append(pl.Series(f"{col}_despiked", despiked))

    new_cols.append(pl.Series("any_flux_spike", any_mask))
    spike_counts["any_flux_spike"] = int(any_mask.sum())
    return flux_df.with_columns(new_cols), spike_counts


def _subsample_for_plots(
    results: list[tswift.SpectralResult], max_n: int = 150
) -> list[tswift.SpectralResult]:
    """Select QC-passing intervals (evenly subsampled if large) for clean spectral plots."""
    good = [
        r
        for r in results
        if r.qc_flags.get("interval_status") == "ok"
        and not r.qc_flags.get("ustar_filter", False)
        and len(r.freq) > 0
    ]
    pool = good if len(good) >= 5 else [r for r in results if len(r.freq) > 0]
    if len(pool) <= max_n:
        return pool
    idx = np.linspace(0, len(pool) - 1, max_n, dtype=int)
    return [pool[i] for i in idx]


def _save_plots(
    station_name: str,
    all_results: list[tswift.SpectralResult],
    plots_dir: Path,
) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    valid_results = [r for r in all_results if len(r.freq) > 0]
    if not valid_results:
        return saved

    plot_subset = _subsample_for_plots(valid_results, max_n=150)

    for name, fn, subset, kwargs in [
        (
            f"{station_name}_cospectra.png",
            plot_cospectra,
            plot_subset,
            {"show_model": True, "show_slope": True},
        ),
        (f"{station_name}_spectra.png", plot_spectra, plot_subset, {}),
        (f"{station_name}_ogive.png", plot_ogive, plot_subset, {}),
        (
            f"{station_name}_summary_timeseries.png",
            plot_summary_timeseries,
            valid_results,
            {},
        ),
    ]:
        out_path = plots_dir / name
        try:
            fig, _ = fn(subset, save_path=out_path, **kwargs)
            if fig is not None:
                plt.close(fig)
                saved.append(str(out_path))
        except Exception as exc:
            print(f"  [warn] failed to generate {name}: {exc}")
            plt.close("all")

    return saved


def process_station(
    station_name: str,
    lumped_root: Path = LUMPED_ROOT,
    results_root: Path = RESULTS_ROOT,
    averaging_period: float = 60.0,
    tau_scalar: float = 0.02,
    raw_spike_filter: str = "ukde_hourly",
    min_sig_strgth: float | None = None,
    ukde_prob_threshold: float = 1e-4,
    ukde_max_iter: int = 3,
    ukde_bulk_iqr: float = 4.0,
    raw_sigma: float = 5.0,
    raw_period: str = "30s",
    flux_mad_threshold: float | None = None,
    overwrite: bool = False,
    max_weeks: int | None = None,
) -> Path:
    meta = load_station_metadata(station_name)
    in_dir = lumped_root / station_name
    weekly_files = sorted(in_dir.glob(f"{station_name}_*_W*.parquet"))
    if not weekly_files:
        raise FileNotFoundError(
            f"No weekly Parquet files found in {in_dir}. Run lump_time_series.py first."
        )
    if max_weeks is not None:
        weekly_files = weekly_files[:max_weeks]

    out_dir = results_root / station_name
    weeks_out = out_dir / "weeks"
    plots_dir = out_dir / "plots"
    weeks_out.mkdir(parents=True, exist_ok=True)

    instrument = tswift.InstrumentConfig(
        model="IRGASON",
        irga_type="open_path",
        tau_co2=tau_scalar,
        tau_h2o=tau_scalar,
    )

    print(f"\n=== TaylorSwift Processing: {station_name} ({meta.site_id}) ===")
    print(f"  Site: {meta.site_name} (IGBP={meta.igbp}, lat={meta.latitude:.4f}, lon={meta.longitude:.4f})")
    print(
        f"  Averaging={averaging_period:.0f} min | tau_co2/h2o={tau_scalar} s | "
        f"raw_spike_filter={raw_spike_filter} | flux_mad_threshold={flux_mad_threshold}"
    )
    print(
        f"  Daily crop heights loaded: {len(meta.daily_canopy_heights)} days (fallback={meta.z_canopy_default} m)"
    )
    print(f"  IRGASON heights: "
          f"{[(r.active_date.strftime('%Y-%m-%d') if r.active_date else 'default', r.value) for r in meta.irgason_heights]}")
    print(f"  Weekly files to process: {len(weekly_files)}")

    all_results: list[tswift.SpectralResult] = []
    flux_frames: list[pl.DataFrame] = []
    spectra_frames: list[pl.DataFrame] = []
    total_raw_diag_masked = 0
    total_raw_sig_masked = 0
    total_raw_spikes_masked = 0

    for idx, wf in enumerate(weekly_files, 1):
        stem = wf.stem
        flux_week_path = weeks_out / f"{stem}_fluxes.parquet"
        spec_week_path = weeks_out / f"{stem}_spectra.parquet"

        df = pl.read_parquet(wf)
        if len(df) == 0:
            continue

        df, raw_stats = apply_raw_spike_filter(
            df,
            mode=raw_spike_filter,
            sigma=raw_sigma,
            period=raw_period,
            min_sig_strgth=min_sig_strgth,
            ukde_prob_threshold=ukde_prob_threshold,
            ukde_max_iter=ukde_max_iter,
            ukde_bulk_iqr=ukde_bulk_iqr,
            averaging_period_min=averaging_period,
        )
        total_raw_diag_masked += raw_stats["diag_masked"]
        total_raw_sig_masked += raw_stats["sig_masked"]
        total_raw_spikes_masked += raw_stats["spikes_masked"]

        fs = _infer_sampling_freq(df)
        mid_ts = df["TIMESTAMP"][len(df) // 2]
        z_meas = meta.get_z_measurement(mid_ts)
        z_canopy = min(meta.get_z_canopy(mid_ts), 0.9 * z_meas)

        site_config = tswift.SiteConfig(
            z_measurement=z_meas,
            z_canopy=z_canopy,
            latitude=meta.latitude,
            longitude=meta.longitude,
            sampling_freq=fs,
            averaging_period=averaging_period,
        )

        results = tswift.process_file(df, site_config)
        if not results:
            print(f"  [{idx}/{len(weekly_files)}] {wf.name}: 0 valid intervals (fs={fs} Hz)")
            continue

        results = tswift.enrich_results_with_means(results, df, site_config)
        results = tswift.apply_spectral_corrections(
            results,
            site_config,
            instrument,
            apply_high_freq=True,
            apply_low_freq=True,
            apply_wpl=True,
            method="massman",
        )
        results = tswift.run_qc(results)

        all_results.extend(results)

        flux_df = tswift.results_to_dataframe(results).with_columns(
            pl.lit(station_name).alias("station"),
            pl.lit(meta.site_id).alias("site_id"),
            pl.lit(wf.name).alias("source_week_file"),
            pl.lit(fs).alias("sampling_freq_hz"),
            pl.lit(averaging_period).alias("averaging_period_min"),
            pl.lit(tau_scalar).alias("tau_scalar_s"),
            pl.lit(z_meas).alias("z_measurement_m"),
            pl.lit(z_canopy).alias("z_canopy_m"),
        )
        spec_df = tswift.spectra_to_dataframe(results)

        if overwrite or not flux_week_path.exists():
            flux_df.write_parquet(flux_week_path, compression="zstd")
        if overwrite or not spec_week_path.exists():
            spec_df.write_parquet(spec_week_path, compression="zstd")

        flux_frames.append(flux_df)
        spectra_frames.append(spec_df)

        n_ok = sum(1 for r in results if r.qc_flags.get("interval_status") == "ok")
        n_wpl = sum(1 for r in results if r.qc_flags.get("wpl_status") == "applied")
        print(
            f"  [{idx}/{len(weekly_files)}] {wf.name}: "
            f"{len(results)} intervals (ok={n_ok}, wpl={n_wpl}, fs={fs} Hz, z={z_meas} m, z_c={z_canopy:.2f} m)"
        )

    if not flux_frames:
        raise RuntimeError(f"No valid intervals produced for {station_name}")

    combined_flux = pl.concat(flux_frames, how="diagonal_relaxed").sort("timestamp_start")
    combined_spec = pl.concat(spectra_frames, how="diagonal_relaxed")

    flux_spike_counts: dict[str, int] = {}
    if flux_mad_threshold is not None:
        combined_flux, flux_spike_counts = apply_flux_level_spike_filter(
            combined_flux, mad_threshold=flux_mad_threshold
        )
        print(f"  Flux-level MAD spike filter (threshold={flux_mad_threshold}): {flux_spike_counts}")

    flux_pq = out_dir / f"{station_name}_fluxes.parquet"
    flux_csv = out_dir / f"{station_name}_fluxes.csv"
    spec_pq = out_dir / f"{station_name}_spectra.parquet"

    combined_flux.write_parquet(flux_pq, compression="zstd")
    combined_flux.write_csv(flux_csv)
    combined_spec.write_parquet(spec_pq, compression="zstd")

    saved_plots = _save_plots(station_name, all_results, plots_dir)

    # Build summary stats JSON
    def _med(col: str) -> float | None:
        if col not in combined_flux.columns:
            return None
        s = combined_flux[col].drop_nulls().drop_nans()
        return round(float(s.median()), 4) if len(s) > 0 else None

    status_counts = (
        combined_flux.group_by("interval_status").len().to_dicts()
        if "interval_status" in combined_flux.columns
        else []
    )
    wpl_counts = (
        combined_flux.group_by("wpl_status").len().to_dicts()
        if "wpl_status" in combined_flux.columns
        else []
    )
    slope_wT_counts = (
        combined_flux.group_by("slope_class_wT").len().to_dicts()
        if "slope_class_wT" in combined_flux.columns
        else []
    )

    summary = {
        "station": station_name,
        "site_id": meta.site_id,
        "site_name": meta.site_name,
        "igbp": meta.igbp,
        "averaging_period_min": averaging_period,
        "tau_scalar_s": tau_scalar,
        "raw_spike_filter": raw_spike_filter,
        "min_sig_strgth": min_sig_strgth,
        "ukde_prob_threshold": ukde_prob_threshold,
        "ukde_max_iter": ukde_max_iter,
        "ukde_bulk_iqr": ukde_bulk_iqr,
        "raw_diag_masked_samples": total_raw_diag_masked,
        "raw_sig_masked_samples": total_raw_sig_masked,
        "raw_spikes_replaced_samples": total_raw_spikes_masked,
        "flux_mad_threshold": flux_mad_threshold,
        "flux_spike_counts": flux_spike_counts,
        "weekly_files_processed": len(weekly_files),
        "total_intervals": len(combined_flux),
        "start_timestamp": str(combined_flux["timestamp_start"].min()),
        "end_timestamp": str(combined_flux["timestamp_end"].max()),
        "interval_status_counts": status_counts,
        "wpl_status_counts": wpl_counts,
        "slope_class_wT_counts": slope_wT_counts,
        "medians": {
            "u_mean_ms": _med("u_mean"),
            "ustar_ms": _med("ustar"),
            "T_mean_C": _med("T_mean"),
            "H_raw_Wm2": _med("H"),
            "H_corrected_Wm2": _med("H_corrected"),
            "cf_wT": _med("cf_wT"),
            "cf_wu": _med("cf_wu"),
            "cf_wCO2": _med("cf_wCO2"),
            "cf_wH2O": _med("cf_wH2O"),
            "wpl_Fc": _med("wpl_Fc"),
            "wpl_Fe": _med("wpl_Fe"),
        },
        "outputs": {
            "fluxes_parquet": str(flux_pq),
            "fluxes_csv": str(flux_csv),
            "spectra_parquet": str(spec_pq),
            "plots": saved_plots,
        },
    }

    summary_path = out_dir / f"{station_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done {station_name}: {len(combined_flux):,} intervals -> {flux_pq}")
    print(f"  Summary: {summary_path}")
    print(f"  Plots: {len(saved_plots)} saved in {plots_dir}")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TaylorSwift spectral/flux workflow on weekly lumped Parquet files."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--station", nargs="+", help="One or more station folder names.")
    group.add_argument("--all", action="store_true", help="Process all registered stations.")
    parser.add_argument("--averaging-period", type=float, default=60.0, help="Minutes (default 60).")
    parser.add_argument("--tau-scalar", type=float, default=0.02, help="IRGA CO2/H2O time constant [s] (default 0.02).")
    parser.add_argument(
        "--raw-spike-filter",
        choices=["none", "ukde_hourly", "ukde", "diag_and_sigma"],
        default="ukde_hourly",
        help="High-frequency spike filter before process_file (default: ukde_hourly).",
    )
    parser.add_argument("--min-sig-strgth", type=float, default=0.7, help="Min IRGA CO2/H2O signal strength (pass <=0 to disable; default 0.7).")
    parser.add_argument("--ukde-prob", type=float, default=1e-4, help="UKDE prob_threshold (default 1e-4).")
    parser.add_argument("--ukde-iter", type=int, default=3, help="UKDE max_iter (default 3).")
    parser.add_argument("--ukde-iqr", type=float, default=4.0, help="UKDE bulk_iqr (default 4.0).")
    parser.add_argument("--raw-sigma", type=float, default=5.0, help="Sigma threshold for diag_and_sigma (default 5.0).")
    parser.add_argument("--raw-period", type=str, default="30s", help="Rolling window for diag_and_sigma (default 30s).")
    parser.add_argument(
        "--flux-mad-threshold",
        type=float,
        default=0.0,
        help="Optional MAD threshold for interval flux spike flags (<=0 disables; default 0).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing week outputs.")
    parser.add_argument("--max-weeks", type=int, default=None, help="Limit weeks (for testing).")
    args = parser.parse_args()

    mad_thresh = args.flux_mad_threshold if args.flux_mad_threshold and args.flux_mad_threshold > 0 else None
    min_sig = args.min_sig_strgth if args.min_sig_strgth and args.min_sig_strgth > 0 else None
    stations = list_stations() if args.all else args.station
    for st in stations:
        process_station(
            st,
            averaging_period=args.averaging_period,
            tau_scalar=args.tau_scalar,
            raw_spike_filter=args.raw_spike_filter,
            min_sig_strgth=min_sig,
            ukde_prob_threshold=args.ukde_prob,
            ukde_max_iter=args.ukde_iter,
            ukde_bulk_iqr=args.ukde_iqr,
            raw_sigma=args.raw_sigma,
            raw_period=args.raw_period,
            flux_mad_threshold=mad_thresh,
            overwrite=args.overwrite,
            max_weeks=args.max_weeks,
        )


if __name__ == "__main__":
    main()
