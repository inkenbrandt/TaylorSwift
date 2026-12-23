"""Run the full TaylorSwift spectral & flux workflow on weekly lumped Parquet files.

Workflow per weekly file:
  1. Load weekly Parquet, detect sensor suite (IRGASON, CSAT3_KH20, or MIXED), infer fs (10/20 Hz)
  2. Configure SiteConfig & InstrumentConfig from station metadata (heights, elevation, lag window)
  3. High-frequency despiking (UKDE per averaging window) + KH20 Beer-Lambert conversion if needed
  4. tswift.process_file()               -> FFT spectra/cospectra + VM97 screening + lag alignment
  5. tswift.enrich_results_with_means()  -> mean CO2, H2O, PA for WPL & moist-air thermodynamics
  6. tswift.apply_spectral_corrections() -> Massman high/low-freq + WPL + coupled Schotanus LE, ET & H_true
     (plus Oren et al. 1998 O2 cross-sensitivity correction for CSAT3_KH20)
  7. tswift.run_qc()                     -> inertial-subrange slopes + u* filter
  8. Export combined fluxes Parquet/CSV, AmeriFlux-format .dat, spectra Parquet, summary JSON,
     and diagnostic plots (including spectrally corrected LE & ET time-series diagnostics).

Usage:
    python process_taylorswift.py --station Green_River --overwrite
    python process_taylorswift.py --all --workers 4 --overwrite
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

_PIPELINE_DIR = Path(__file__).resolve().parent
if str(_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_DIR))

from station_registry import (  # noqa: E402
    DATA_DOWNLOADS_ROOT,
    DRIVE_LETTER,
    LUMPED_ROOT,
    RESULTS_ROOT,
    StationMeta,
    list_stations,
    load_station_metadata,
)

# Prefer repo src/ relative to examples/TaylorSwift_Pipeline/, then D:/ fallback
for _cand_src in (
    _PIPELINE_DIR.parent.parent / "src",
    DATA_DOWNLOADS_ROOT / "TaylorSwift" / "src",
):
    if (_cand_src / "TaylorSwift").is_dir() and str(_cand_src) not in sys.path:
        sys.path.insert(0, str(_cand_src))
        break

import TaylorSwift as tswift  # noqa: E402
from TaylorSwift import thermo as ts_thermo  # noqa: E402
from TaylorSwift.constants import CP_DRY_AIR, R_SPECIFIC, T_ZERO_C  # noqa: E402
from TaylorSwift.corrections import (  # noqa: E402
    shadow_correction,
    webb_pearman_leuning,
)
from TaylorSwift.despike import mad_outliers, rolling_sigma_filter  # noqa: E402
from TaylorSwift.plotting import (  # noqa: E402
    plot_cospectra,
    plot_ogive,
    plot_spectra,
    plot_summary_timeseries,
)

NLDAS_DIR = Path(f"{DRIVE_LETTER}:/FLUX/database/nldas/nldas_results")

# Default Campbell EasyFlux OPKH / UGS KH20 + CSAT3 sensor parameters
DEFAULT_KH20_PATH_CM = 1.24          # optical path length [cm]
DEFAULT_KH20_KW = -0.147             # water-vapor absorption coeff [ln(mV) m^3 g^-1 cm^-1]
DEFAULT_KH20_KO = -0.0045            # oxygen absorption coeff [ln(mV) m^3 g^-1 cm^-1]
DEFAULT_KH20_SEP_X_M = 0.15          # lateral x separation from CSAT [m]
DEFAULT_KH20_SEP_Y_M = 0.15          # longitudinal y separation from CSAT [m]
DEFAULT_KH20_TAU_S = 0.01            # KH20 electronics time constant [s]
DEFAULT_CSAT3_PATH_M = 0.1155        # CSAT3/CSAT3B acoustic path length [m]
DEFAULT_KH20_MIN_MV = 1.0            # reject EasyFlux 1e-7 mV clamp & floating-zero noise
DEFAULT_KH20_MAX_MV = 4500.0         # reject EasyFlux 4500 mV saturation clamp

# Per-station scalar cross-covariance lag search window [s] (0.5 s = +/-5 samples at 10 Hz)
STATION_MAX_LAG_SECONDS: dict[str, float] = {
    "Wellington": 0.5,
}

# Columns guaranteed to exist on every weekly & combined flux table
_REQUIRED_ENERGY_COLS = ("LE", "ET", "H_true", "Ta_sonic_adj_C", "rho_cp")


def _elevation_pressure_kpa(elevation_m: float) -> float:
    """Standard atmosphere barometric pressure [kPa] at station elevation [m]."""
    elev = max(0.0, float(elevation_m)) if np.isfinite(elevation_m) else 0.0
    return round(101.325 * (1.0 - 2.25577e-5 * elev) ** 5.25588, 3)


def _load_nldas_hourly(site_id: str, nldas_dir: Path = NLDAS_DIR) -> pl.DataFrame | None:
    """Load hourly NLDAS pressure [kPa] and water-vapor density [g m^-3] in local MST."""
    p = nldas_dir / f"{site_id}_nldas.csv"
    if not p.exists():
        return None
    try:
        df_n = pl.read_csv(
            p,
            columns=["timestamp_local", "temp_K", "pressure_pa", "ea_kpa"],
            infer_schema_length=2000,
            ignore_errors=True,
        )
        rv = R_SPECIFIC["water_vapor"]
        out = (
            df_n.with_columns(
                pl.col("timestamp_local")
                .str.to_datetime("%Y-%m-%d %H:%M:%S", time_unit="us", strict=False)
                .dt.truncate("1h")
                .alias("hour_ts"),
                (pl.col("pressure_pa").cast(pl.Float64, strict=False) / 1000.0).alias("nldas_pa_kpa"),
                (
                    1000.0
                    * (pl.col("ea_kpa").cast(pl.Float64, strict=False) * 1000.0)
                    / (rv * pl.col("temp_K").cast(pl.Float64, strict=False))
                ).alias("nldas_h2o_gm3"),
            )
            .filter(pl.col("hour_ts").is_not_null())
            .select(["hour_ts", "nldas_pa_kpa", "nldas_h2o_gm3"])
            .unique(subset=["hour_ts"], keep="first")
            .sort("hour_ts")
        )
        return out if len(out) > 0 else None
    except Exception:
        return None


def prepare_kh20_dataframe(
    df: pl.DataFrame,
    *,
    mode: str = "ukde_hourly",
    sigma: float = 5.0,
    period: str = "30s",
    ukde_prob_threshold: float = 1e-4,
    ukde_max_iter: int = 3,
    ukde_bulk_iqr: float = 4.0,
    averaging_period_min: float = 60.0,
    kh20_path_cm: float = DEFAULT_KH20_PATH_CM,
    kh20_kw: float = DEFAULT_KH20_KW,
    kh20_min_mv: float = DEFAULT_KH20_MIN_MV,
    kh20_max_mv: float = DEFAULT_KH20_MAX_MV,
    elev_pressure_kpa: float = 88.0,
    nldas_hourly: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Convert a CSAT3 + KH20 high-frequency frame to canonical columns for process_file().

    Applies:
      1. Sonic & KH20 diagnostic/sentinel/clamp masking (rejects <=1 mV clamp & >=4500 mV saturation)
      2. CSAT3 transducer shadow correction (Horst, Wilczak & Cook 2015)
      3. High-frequency despiking (UKDE per averaging window, whole-week UKDE, or rolling sigma)
         on Ux, Uy, Uz, T_SONIC, and ln(volt_KH20)
      4. Beer-Lambert conversion of ln(volt_KH20) fluctuations (d(ln V) / (x_cm * Kw)) anchored per
         averaging block to ambient mean water-vapor density (valid T/RH probe or NLDAS fallback)
      5. Validated barometric pressure PA [kPa] (60..110 kPa measured, else NLDAS, else elevation)
    """
    stats: dict[str, int] = {"diag_masked": 0, "sig_masked": 0, "spikes_masked": 0}
    if len(df) == 0:
        return df, stats

    # 1. Sonic diagnostic & sentinel masking
    sonic_exprs: list[pl.Expr] = []
    for col in _SONIC_COLS:
        if col not in df.columns:
            continue
        diag_bad = pl.col(col).is_in([-99999.0, -9999.0, -7999.0, -999.0])
        if "diag_sonic" in df.columns:
            diag_bad = diag_bad | (pl.col("diag_sonic").fill_null(0.0) != 0.0)
        if mode != "none":
            stats["diag_masked"] += int(df.select(diag_bad.sum()).item() or 0)
            sonic_exprs.append(
                pl.when(diag_bad).then(None).otherwise(pl.col(col).fill_nan(None)).cast(pl.Float64).alias(col)
            )
        else:
            sonic_exprs.append(pl.col(col).fill_nan(None).cast(pl.Float64).alias(col))
    if sonic_exprs:
        df = df.with_columns(sonic_exprs)

    # 2. KH20 voltage diagnostic & clamp masking -> _ln_kh
    if "volt_KH20" in df.columns:
        v_col = pl.col("volt_KH20").cast(pl.Float64, strict=False).fill_nan(None)
        kh_diag_bad = v_col.is_in([-99999.0, -9999.0, -7999.0, -999.0])
        if "diag_kh20" in df.columns:
            kh_diag_bad = kh_diag_bad | (pl.col("diag_kh20").fill_null(0.0) != 0.0)
        kh_range_bad = v_col.is_not_null() & ((v_col <= kh20_min_mv) | (v_col >= kh20_max_mv))
        stats["diag_masked"] += int(df.select(kh_diag_bad.sum()).item() or 0)
        stats["sig_masked"] += int(df.select((kh_range_bad & ~kh_diag_bad).sum()).item() or 0)
        valid_v = pl.when(kh_diag_bad | kh_range_bad).then(None).otherwise(v_col)
        df = df.with_columns(valid_v.log().alias("_ln_kh"))
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("_ln_kh"))

    # 3. CSAT3 transducer shadow correction on finite sonic triples
    ux = df["Ux"].to_numpy().astype(np.float64, copy=True)
    uy = df["Uy"].to_numpy().astype(np.float64, copy=True)
    uz = df["Uz"].to_numpy().astype(np.float64, copy=True)
    fin_wind = np.isfinite(ux) & np.isfinite(uy) & np.isfinite(uz)
    if fin_wind.any():
        ux_c, uy_c, uz_c = shadow_correction(ux[fin_wind], uy[fin_wind], uz[fin_wind])
        ux[fin_wind] = ux_c
        uy[fin_wind] = uy_c
        uz[fin_wind] = uz_c
        df = df.with_columns(
            pl.Series("Ux", ux),
            pl.Series("Uy", uy),
            pl.Series("Uz", uz),
        )

    # 4. High-frequency despiking on sonic + _ln_kh
    despike_cols = [c for c in (*_SONIC_COLS, "_ln_kh") if c in df.columns]
    trunc_str = f"{int(round(averaging_period_min))}m"
    if mode == "ukde_hourly":
        parts: list[pl.DataFrame] = []
        for _, grp in df.group_by(pl.col("TIMESTAMP").dt.truncate(trunc_str), maintain_order=True):
            active_cols = [c for c in despike_cols if grp[c].drop_nulls().len() >= 20]
            if len(grp) < 20 or not active_cols:
                parts.append(grp)
                continue
            orig_arrays = {c: grp[c].to_numpy() for c in active_cols}
            cleaned = tswift.despike_dataframe(
                grp,
                columns=active_cols,
                prob_threshold=ukde_prob_threshold,
                max_iter=ukde_max_iter,
                bulk_iqr=ukde_bulk_iqr,
                verbose=False,
            )
            for c in active_cols:
                a0 = orig_arrays[c]
                a1 = cleaned[c].cast(pl.Float64).to_numpy()
                fin = np.isfinite(a0)
                stats["spikes_masked"] += int((fin & (~np.isfinite(a1) | (a0 != a1))).sum())
            parts.append(cleaned)
        df = pl.concat(parts, how="vertical_relaxed") if parts else df
    elif mode == "ukde":
        active_cols = [c for c in despike_cols if df[c].drop_nulls().len() >= 20]
        if active_cols:
            orig_arrays = {c: df[c].to_numpy() for c in active_cols}
            df = tswift.despike_dataframe(
                df,
                columns=active_cols,
                prob_threshold=ukde_prob_threshold,
                max_iter=ukde_max_iter,
                bulk_iqr=ukde_bulk_iqr,
                verbose=False,
            )
            for c in active_cols:
                a0 = orig_arrays[c]
                a1 = df[c].cast(pl.Float64).to_numpy()
                fin = np.isfinite(a0)
                stats["spikes_masked"] += int((fin & (~np.isfinite(a1) | (a0 != a1))).sum())
    elif mode == "diag_and_sigma":
        for col in despike_cols:
            if df[col].drop_nulls().len() < 20:
                continue
            before_nulls = int(df[col].is_null().sum())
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
            after_nulls = int(df[col].is_null().sum())
            stats["spikes_masked"] += max(0, after_nulls - before_nulls)
    elif mode != "none":
        raise ValueError(
            f"Unknown raw_spike_filter mode '{mode}'. "
            "Use 'none', 'ukde_hourly', 'ukde', or 'diag_and_sigma'."
        )

    # 5. Attach hourly NLDAS fallback if available
    df = df.with_columns(pl.col("TIMESTAMP").dt.truncate("1h").alias("_hour_ts"))
    if nldas_hourly is not None:
        df = df.join(nldas_hourly, left_on="_hour_ts", right_on="hour_ts", how="left")
    else:
        df = df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("nldas_pa_kpa"),
            pl.lit(None, dtype=pl.Float64).alias("nldas_h2o_gm3"),
        )

    # Validated barometric pressure PA [kPa]
    if "PA" in df.columns:
        raw_p = pl.col("PA").cast(pl.Float64, strict=False).fill_nan(None)
    elif "amb_press" in df.columns:
        raw_p = pl.col("amb_press").cast(pl.Float64, strict=False).fill_nan(None)
    else:
        raw_p = pl.lit(None, dtype=pl.Float64)

    valid_meas_p = pl.when(raw_p.is_between(60.0, 110.0)).then(raw_p).otherwise(None)
    pa_expr = pl.coalesce([valid_meas_p, pl.col("nldas_pa_kpa"), pl.lit(elev_pressure_kpa)]).alias("PA")
    pa_src_expr = (
        pl.when(valid_meas_p.is_not_null())
        .then(pl.lit("measured"))
        .when(pl.col("nldas_pa_kpa").is_not_null())
        .then(pl.lit("nldas"))
        .otherwise(pl.lit("elevation_fallback"))
        .alias("_pa_src")
    )
    df = df.with_columns(pa_expr, pa_src_expr)

    # Ambient background H2O density [g m^-3] from valid probe TA/RH or NLDAS
    rv = R_SPECIFIC["water_vapor"]
    if "TA_1_1_1" in df.columns and "RH_1_1_1" in df.columns:
        ta = df["TA_1_1_1"].cast(pl.Float64, strict=False).to_numpy()
        rh = df["RH_1_1_1"].cast(pl.Float64, strict=False).to_numpy()
        ts_arr = df["T_SONIC"].to_numpy()
        valid_probe = (
            np.isfinite(ta)
            & np.isfinite(rh)
            & (ta >= -45.0)
            & (ta <= 55.0)
            & (rh >= 0.5)
            & (rh <= 105.0)
            & (~np.isfinite(ts_arr) | (np.abs(ta - ts_arr) <= 12.0))
        )
        probe_h2o = np.full(len(df), np.nan, dtype=np.float64)
        if valid_probe.any():
            es_kpa = ts_thermo.tetens(ta[valid_probe])
            ea_pa = (np.clip(rh[valid_probe], 0.5, 100.0) / 100.0) * es_kpa * 1000.0
            probe_h2o[valid_probe] = 1000.0 * ts_thermo.calc_pV(
                ea_pa, ta[valid_probe] + T_ZERO_C, Rv=rv
            )
        df = df.with_columns(pl.Series("_probe_h2o", probe_h2o).fill_nan(None))
    else:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias("_probe_h2o"))

    df = df.with_columns(
        pl.coalesce([pl.col("_probe_h2o"), pl.col("nldas_h2o_gm3"), pl.lit(5.0)]).alias("_h2o_bg")
    )

    # 6. Beer-Lambert H2O_density [g m^-3] per averaging block:
    #    H2O_density(t) = mean(_h2o_bg)_block + (ln_V(t) - mean(ln_V)_block) / (x_cm * Kw)
    xkw = float(kh20_path_cm) * float(kh20_kw)  # negative [ln(mV) m^3 g^-1]
    if abs(xkw) < 1e-9:
        raise ValueError(f"Invalid KH20 calibration product x*Kw = {xkw}")

    df = df.with_columns(
        pl.col("TIMESTAMP").dt.truncate(trunc_str).alias("_blk"),
    )
    df = df.with_columns(
        pl.when(pl.col("_ln_kh").is_not_null())
        .then(
            (
                pl.col("_h2o_bg").mean().over("_blk")
                + (pl.col("_ln_kh") - pl.col("_ln_kh").mean().over("_blk")) / xkw
            ).clip(lower_bound=0.0)
        )
        .otherwise(None)
        .alias("H2O_density"),
        pl.lit(None, dtype=pl.Float64).alias("CO2_density"),
    )

    drop_tmp = [
        c
        for c in ("_ln_kh", "_hour_ts", "nldas_pa_kpa", "nldas_h2o_gm3", "_probe_h2o", "_h2o_bg", "_blk")
        if c in df.columns
    ]
    return df.drop(drop_tmp), stats


def _apply_kh20_o2_and_wpl(
    results: list[tswift.SpectralResult],
    df: pl.DataFrame,
    *,
    kh20_kw: float = DEFAULT_KH20_KW,
    kh20_ko: float = DEFAULT_KH20_KO,
    fallback_pressure_kpa: float = 88.0,
) -> list[tswift.SpectralResult]:
    """Apply Oren et al. (1998) KH20 O2 cross-sensitivity and H2O-only WPL + Schotanus LE/ET."""
    # O2 dry-air constants: Co=0.2095 mol/mol, Mo=32.0 g/mol, Ru=8.31446e-3 kPa m^3/(mol K)
    co_mo_over_ru = (0.2095 * 32.0) / 8.31446e-3
    ko_over_kw = abs(float(kh20_ko) / float(kh20_kw))

    has_pa_src = "_pa_src" in df.columns
    for res in results:
        flags = res.qc_flags
        flags["sensor_suite"] = "CSAT3_KH20"
        flags.setdefault("LE", np.nan)
        flags.setdefault("ET", np.nan)
        cov_wt = flags.get("cov_wT_corrected", np.nan)
        cov_wh2o = flags.get("cov_wH2O_corrected", np.nan)
        h_corr = flags.get("H_corrected", np.nan)

        prereqs = {
            "h2o_mean": res.h2o_mean,
            "T_mean": res.T_mean,
            "cov_wT_corrected": cov_wt,
            "cov_wH2O_corrected": cov_wh2o,
            "H_corrected": h_corr,
        }
        missing = [k for k, v in prereqs.items() if v is None or not np.isfinite(v)]
        if missing:
            flags["wpl_status"] = "missing_prerequisites"
            flags["wpl_missing_prerequisites"] = ",".join(missing)
            flags["kh20_o2_correction"] = np.nan
            flags["cov_wH2O_o2_corrected"] = np.nan
            flags["wpl_Fc"] = np.nan
            flags["wpl_Fe"] = np.nan
            flags["wpl_Fc_correction"] = np.nan
            flags["wpl_Fe_correction"] = np.nan
            continue

        pressure = res.P_mean
        pa_source = "measured"
        if pressure is None or not np.isfinite(pressure) or not (60.0 <= pressure <= 110.0):
            pressure = fallback_pressure_kpa
            pa_source = "elevation_fallback"
        elif has_pa_src and res.timestamp_start is not None and res.timestamp_end is not None:
            sub_src = df.filter(
                (pl.col("TIMESTAMP") >= res.timestamp_start)
                & (pl.col("TIMESTAMP") < res.timestamp_end)
            )["_pa_src"]
            if len(sub_src) > 0 and sub_src[0] is not None:
                pa_source = str(sub_src[0])

        t_k = res.T_mean + T_ZERO_C
        if t_k <= 0 or pressure <= 0 or res.h2o_mean < 0:
            flags["wpl_status"] = "invalid_prerequisites"
            continue

        # Oren et al. (1998) / Tanner et al. (1993) O2 cross-sensitivity [g m^-2 s^-1]
        delta_o2 = co_mo_over_ru * (pressure / (t_k**2)) * ko_over_kw * cov_wt
        fe_o2_corr = cov_wh2o + delta_o2

        wpl = tswift.wpl_correction(
            Fc_raw=0.0,
            Fe_raw=fe_o2_corr,
            H=h_corr,
            T_mean=res.T_mean,
            P_mean=pressure,
            co2_mean=0.0,
            h2o_mean=res.h2o_mean,
        )
        flags["kh20_o2_correction"] = float(delta_o2)
        flags["cov_wH2O_o2_corrected"] = float(fe_o2_corr)
        flags["wpl_status"] = "applied_h2o_only"
        flags["wpl_pressure_source"] = pa_source
        flags["wpl_pressure_kpa"] = float(pressure)
        flags["wpl_missing_prerequisites"] = ""
        flags["wpl_Fc"] = np.nan
        flags["wpl_Fc_correction"] = np.nan
        flags["wpl_Fe"] = float(wpl["Fe_wpl"])
        flags["wpl_Fe_correction"] = float(wpl["Fe_correction"])

        # Coupled WPL + Schotanus LE, ET, and H_true using O2-corrected H2O covariance
        pv = float(res.h2o_mean) * 1e-3
        p_pa = float(pressure) * 1000.0
        ta_k = float(ts_thermo.calc_Tsa_sonic_temp(t_k, p_pa, pv))
        if ta_k > 0.0:
            e_pa = float(ts_thermo.calc_E(pv, ta_k))
            pd_air = (p_pa - e_pa) / (R_SPECIFIC["dry_air"] * ta_k)
            if pd_air > 0.0:
                ta_c = float(ts_thermo.convert_KtoC(ta_k))
                q_spec = float(ts_thermo.calc_Q(p_pa, e_pa))
                cp_moist = CP_DRY_AIR * (1.0 + 0.84 * q_spec)
                rho_moist = pd_air + pv
                lamb = float(ts_thermo.latent_heat_vaporization(ta_k))
                le_val = float(
                    webb_pearman_leuning(
                        lamb=lamb,
                        Tsa=ta_k,
                        pVavg=pv,
                        Uz_Ta=float(cov_wt),
                        Uz_pV=float(fe_o2_corr) * 1e-3,
                        p=rho_moist,
                        Cp=cp_moist,
                        pD=pd_air,
                    )
                )
                flags["Ta_sonic_adj_C"] = ta_c
                flags["rho_cp"] = float(rho_moist * cp_moist)
                flags["LE"] = le_val
                flags["ET"] = float(ts_thermo.latent_heat_to_et(le_val, ta_c))
                flags["H_true"] = float(rho_moist * cp_moist * cov_wt - 0.07 * le_val)
                flags["H_true_schotanus_applied"] = True

    return results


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


def _ensure_energy_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Guarantee LE, ET, H_true, Ta_sonic_adj_C, and rho_cp exist as Float64 columns."""
    missing_exprs = [
        pl.lit(None, dtype=pl.Float64).alias(col)
        for col in _REQUIRED_ENERGY_COLS
        if col not in df.columns
    ]
    return df.with_columns(missing_exprs) if missing_exprs else df


def _safe_results_to_dataframe(results: list[tswift.SpectralResult]) -> pl.DataFrame:
    """Convert SpectralResults to Polars DataFrame safely when >100 intervals have sparse QC flags."""
    if len(results) <= 50:
        return _ensure_energy_columns(tswift.results_to_dataframe(results))
    chunks = [
        tswift.results_to_dataframe(results[i : i + 50])
        for i in range(0, len(results), 50)
    ]
    cleaned = []
    for ch in chunks:
        non_null_cols = [c for c, dt in ch.schema.items() if dt != pl.Null]
        cleaned.append(ch.select(non_null_cols))
    return _ensure_energy_columns(pl.concat(cleaned, how="diagonal_relaxed"))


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

    # 1. Mask missing sentinels, non-zero diagnostic flags, and low IRGA signal strength
    exprs: list[pl.Expr] = []
    for col in _ALL_FLUX_CHANNELS:
        if col not in df.columns:
            continue
        diag_bad = pl.col(col).is_in([-99999.0, -9999.0, -7999.0, -999.0])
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

    Adds boolean flag columns (`spike_H`, `spike_Fc`, `spike_Fe`, `spike_LE`, `spike_ET`,
    `any_flux_spike`) and despiked value columns without overwriting original values.
    """
    targets = [
        ("H_corrected", "spike_H"),
        ("wpl_Fc", "spike_Fc"),
        ("wpl_Fe", "spike_Fe"),
        ("LE", "spike_LE"),
        ("ET", "spike_ET"),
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


def _is_plot_candidate(res: tswift.SpectralResult) -> bool:
    return (
        (
            res.qc_flags.get("interval_status") == "ok"
            or (
                res.qc_flags.get("sensor_suite") == "CSAT3_KH20"
                and res.qc_flags.get("interval_status") == "partial"
                and np.isfinite(res.cov_wT)
            )
        )
        and not res.qc_flags.get("ustar_filter", False)
        and len(res.freq) > 0
    )


def _compact_results_for_plots(
    results: list[tswift.SpectralResult], max_spectral_per_week: int = 8
) -> list[tswift.SpectralResult]:
    """Keep full spectral arrays on a small representative subset per week to bound RAM/IPC."""
    candidates = [i for i, r in enumerate(results) if _is_plot_candidate(r)]
    if not candidates:
        candidates = [i for i, r in enumerate(results) if len(r.freq) > 0]
    if len(candidates) > max_spectral_per_week:
        pick = np.linspace(0, len(candidates) - 1, max_spectral_per_week, dtype=int)
        keep_spectral = {candidates[p] for p in pick}
    else:
        keep_spectral = set(candidates)

    empty = np.array([], dtype=np.float64)
    for idx, res in enumerate(results):
        res.corrected_spectra.clear()
        if idx not in keep_spectral:
            res.freq = empty
            res.freq_nd = empty
            res.cosp_wT = empty
            res.cosp_wu = empty
            res.cosp_wCO2 = empty
            res.cosp_wH2O = empty
            res.ncosp_wT = empty
            res.ncosp_wu = empty
            res.ncosp_wCO2 = empty
            res.ncosp_wH2O = empty
            res.spec_u = empty
            res.spec_v = empty
            res.spec_w = empty
            res.spec_T = empty
            res.ogive_wT = empty
            res.ogive_wu = empty
            res.ogive_wCO2 = empty
            res.ogive_wH2O = empty
    return results


def _subsample_for_plots(
    results: list[tswift.SpectralResult], max_n: int = 150
) -> list[tswift.SpectralResult]:
    """Select QC-passing intervals (evenly subsampled if large) for clean spectral plots."""
    good = [r for r in results if _is_plot_candidate(r)]
    pool = good if len(good) >= 5 else [r for r in results if len(r.freq) > 0]
    if len(pool) <= max_n:
        return pool
    idx = np.linspace(0, len(pool) - 1, max_n, dtype=int)
    return [pool[i] for i in idx]


def _plot_le_et_timeseries(
    station_name: str,
    site_id: str,
    combined_flux: pl.DataFrame,
    out_path: Path,
) -> bool:
    """Plot spectrally + WPL-corrected hourly LE, hourly ET, and daily cumulative ET."""
    if "LE" not in combined_flux.columns or "ET" not in combined_flux.columns:
        return False

    valid = combined_flux.filter(
        pl.col("timestamp_end").is_not_null()
        & pl.col("LE").is_not_null()
        & ~pl.col("LE").is_nan()
    ).sort("timestamp_end")
    if len(valid) == 0:
        return False

    ts_end = valid["timestamp_end"].to_numpy()
    le_vals = valid["LE"].cast(pl.Float64).to_numpy()
    et_vals = valid["ET"].cast(pl.Float64).to_numpy()
    avg_hr = float(valid["averaging_period_min"].median() or 60.0) / 60.0

    daily = (
        valid.with_columns(
            pl.col("timestamp_end").dt.truncate("1d").alias("day"),
            (pl.col("ET").cast(pl.Float64) * avg_hr).alias("et_depth_mm"),
        )
        .group_by("day")
        .agg(
            pl.col("et_depth_mm").sum().alias("daily_et_mm"),
            pl.len().alias("n_intervals"),
        )
        .sort("day")
    )

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    axes[0].plot(ts_end, le_vals, color="#007b80", lw=0.6, alpha=0.85)
    axes[0].axhline(0.0, color="k", lw=0.6, alpha=0.5)
    axes[0].set_ylabel("LE [W m⁻²]")
    axes[0].set_title(f"{station_name} ({site_id}) — Spectrally & WPL-Corrected Latent Heat Flux (LE)")

    axes[1].plot(ts_end, et_vals, color="#14639c", lw=0.6, alpha=0.85)
    axes[1].axhline(0.0, color="k", lw=0.6, alpha=0.5)
    axes[1].set_ylabel("ET [mm hr⁻¹]")
    axes[1].set_title("Hourly Evapotranspiration Rate (ET)")

    axes[2].bar(
        daily["day"].to_numpy(),
        daily["daily_et_mm"].to_numpy(),
        width=0.85,
        color="#da5014",
        alpha=0.8,
    )
    axes[2].axhline(0.0, color="k", lw=0.6, alpha=0.5)
    axes[2].set_ylabel("Daily ET [mm d⁻¹]")
    axes[2].set_title("Daily Integrated Evapotranspiration")
    axes[2].set_xlabel("Date")

    for ax in axes:
        ax.grid(True, ls=":", alpha=0.4)
    axes[-1].xaxis.set_major_formatter(mdates.AutoDateFormatter(axes[-1].xaxis.get_major_locator()))

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def _reconstruct_plot_results_from_frames(
    combined_flux: pl.DataFrame,
    combined_spec: pl.DataFrame,
    max_spectral: int = 150,
) -> list[tswift.SpectralResult]:
    """Build lightweight SpectralResult objects from saved Parquet frames when weeks were resumed."""
    results: list[tswift.SpectralResult] = []
    if len(combined_flux) == 0:
        return results

    good_ts: set = set()
    if len(combined_spec) > 0 and "interval_status" in combined_flux.columns:
        cand_df = combined_flux.filter(
            (
                (pl.col("interval_status") == "ok")
                | (
                    (pl.col("sensor_suite") == "CSAT3_KH20")
                    & (pl.col("interval_status") == "partial")
                )
            )
            & ~pl.col("ustar_filter").fill_null(False)
        )
        ts_list = cand_df["timestamp_start"].to_list()
        if len(ts_list) > max_spectral:
            idx = np.linspace(0, len(ts_list) - 1, max_spectral, dtype=int)
            ts_list = [ts_list[i] for i in idx]
        good_ts = set(ts_list)

    spec_by_ts: dict = {}
    if good_ts and len(combined_spec) > 0:
        sub_spec = combined_spec.filter(pl.col("timestamp_start").is_in(list(good_ts))).sort(
            ["timestamp_start", "freq"]
        )
        for ts_key, grp in sub_spec.group_by("timestamp_start", maintain_order=True):
            key = ts_key[0] if isinstance(ts_key, tuple) else ts_key
            spec_by_ts[key] = grp

    for row in combined_flux.select(
        [
            c
            for c in (
                "timestamp_start",
                "timestamp_end",
                "u_mean",
                "ustar",
                "zL",
                "H",
                "sigma_u",
                "sigma_v",
                "sigma_w",
                "sigma_T",
                "sigma_co2",
                "sigma_h2o",
                "cov_wT",
                "cov_wu",
                "cov_wCO2",
                "cov_wH2O",
                "interval_status",
                "ustar_filter",
                "sensor_suite",
            )
            if c in combined_flux.columns
        ]
    ).iter_rows(named=True):
        r = tswift.SpectralResult(
            timestamp_start=row.get("timestamp_start"),
            timestamp_end=row.get("timestamp_end"),
            u_mean=float(row["u_mean"]) if row.get("u_mean") is not None else np.nan,
            ustar=float(row["ustar"]) if row.get("ustar") is not None else np.nan,
            zL=float(row["zL"]) if row.get("zL") is not None else np.nan,
            H=float(row["H"]) if row.get("H") is not None else np.nan,
            sigma_u=float(row["sigma_u"]) if row.get("sigma_u") is not None else np.nan,
            sigma_v=float(row["sigma_v"]) if row.get("sigma_v") is not None else np.nan,
            sigma_w=float(row["sigma_w"]) if row.get("sigma_w") is not None else np.nan,
            sigma_T=float(row["sigma_T"]) if row.get("sigma_T") is not None else np.nan,
            sigma_co2=float(row["sigma_co2"]) if row.get("sigma_co2") is not None else np.nan,
            sigma_h2o=float(row["sigma_h2o"]) if row.get("sigma_h2o") is not None else np.nan,
            cov_wT=float(row["cov_wT"]) if row.get("cov_wT") is not None else np.nan,
            cov_wu=float(row["cov_wu"]) if row.get("cov_wu") is not None else np.nan,
            cov_wCO2=float(row["cov_wCO2"]) if row.get("cov_wCO2") is not None else np.nan,
            cov_wH2O=float(row["cov_wH2O"]) if row.get("cov_wH2O") is not None else np.nan,
        )
        r.qc_flags["interval_status"] = row.get("interval_status")
        r.qc_flags["ustar_filter"] = bool(row.get("ustar_filter") or False)
        if row.get("sensor_suite") is not None:
            r.qc_flags["sensor_suite"] = row.get("sensor_suite")
        grp = spec_by_ts.get(r.timestamp_start)
        if grp is not None:
            r.freq = grp["freq"].to_numpy()
            r.freq_nd = grp["freq_nd"].to_numpy()
            for col in (
                "cosp_wT",
                "cosp_wu",
                "cosp_wCO2",
                "cosp_wH2O",
                "ncosp_wT",
                "ncosp_wu",
                "ncosp_wCO2",
                "ncosp_wH2O",
                "spec_u",
                "spec_v",
                "spec_w",
                "spec_T",
                "ogive_wT",
                "ogive_wu",
                "ogive_wCO2",
                "ogive_wH2O",
            ):
                if col in grp.columns:
                    setattr(r, col, grp[col].to_numpy())
        results.append(r)
    return results


def _save_plots(
    station_name: str,
    site_id: str,
    all_results: list[tswift.SpectralResult],
    combined_flux: pl.DataFrame,
    plots_dir: Path,
) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    spectral_results = [r for r in all_results if len(r.freq) > 0]
    ts_results = [r for r in all_results if r.timestamp_start is not None]

    if spectral_results:
        plot_subset = _subsample_for_plots(spectral_results, max_n=150)
        for name, fn, subset, kwargs in [
            (
                f"{station_name}_cospectra.png",
                plot_cospectra,
                plot_subset,
                {"show_model": True, "show_slope": True},
            ),
            (f"{station_name}_spectra.png", plot_spectra, plot_subset, {}),
            (f"{station_name}_ogive.png", plot_ogive, plot_subset, {}),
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

    if ts_results:
        ts_path = plots_dir / f"{station_name}_summary_timeseries.png"
        try:
            fig, _ = plot_summary_timeseries(ts_results, save_path=ts_path)
            if fig is not None:
                plt.close(fig)
                saved.append(str(ts_path))
        except Exception as exc:
            print(f"  [warn] failed to generate {ts_path.name}: {exc}")
            plt.close("all")

    le_et_path = plots_dir / f"{station_name}_le_et_timeseries.png"
    try:
        if _plot_le_et_timeseries(station_name, site_id, combined_flux, le_et_path):
            saved.append(str(le_et_path))
    except Exception as exc:
        print(f"  [warn] failed to generate {le_et_path.name}: {exc}")
        plt.close("all")

    return saved


def _detect_week_mode(df: pl.DataFrame) -> str:
    """Detect whether a weekly DataFrame is 'IRGASON', 'CSAT3_KH20', or 'MIXED'."""
    has_kh20_col = "volt_KH20" in df.columns
    has_irga_col = "H2O_density" in df.columns and "CO2_density" in df.columns
    if not has_kh20_col:
        return "IRGASON"
    if not has_irga_col:
        return "CSAT3_KH20"
    n_irga = int(df["H2O_density"].drop_nulls().drop_nans().len())
    n_kh20 = int(df["volt_KH20"].drop_nulls().drop_nans().len())
    if n_irga == 0:
        return "CSAT3_KH20"
    if n_kh20 == 0:
        return "IRGASON"
    return "MIXED"


def _process_segment(
    seg_df: pl.DataFrame,
    sensor_suite: str,
    meta: StationMeta,
    *,
    averaging_period: float,
    max_lag_seconds: float = 0.0,
    irga_instrument: tswift.InstrumentConfig,
    kh20_instrument: tswift.InstrumentConfig,
    raw_spike_filter: str,
    min_sig_strgth: float | None,
    ukde_prob_threshold: float,
    ukde_max_iter: int,
    ukde_bulk_iqr: float,
    raw_sigma: float,
    raw_period: str,
    kh20_path_cm: float,
    kh20_kw: float,
    kh20_ko: float,
    kh20_min_mv: float,
    kh20_max_mv: float,
    elev_pressure_kpa: float,
    nldas_hourly: pl.DataFrame | None,
) -> tuple[list[tswift.SpectralResult], dict[str, int], float, float, float]:
    """Process one homogeneous sensor segment (IRGASON or CSAT3_KH20) of a weekly file."""
    if len(seg_df) == 0:
        return [], {"diag_masked": 0, "sig_masked": 0, "spikes_masked": 0}, 10.0, meta.z_measurement_default, meta.z_canopy_default

    if sensor_suite == "CSAT3_KH20":
        proc_df, raw_stats = prepare_kh20_dataframe(
            seg_df,
            mode=raw_spike_filter,
            sigma=raw_sigma,
            period=raw_period,
            ukde_prob_threshold=ukde_prob_threshold,
            ukde_max_iter=ukde_max_iter,
            ukde_bulk_iqr=ukde_bulk_iqr,
            averaging_period_min=averaging_period,
            kh20_path_cm=kh20_path_cm,
            kh20_kw=kh20_kw,
            kh20_min_mv=kh20_min_mv,
            kh20_max_mv=kh20_max_mv,
            elev_pressure_kpa=elev_pressure_kpa,
            nldas_hourly=nldas_hourly,
        )
    else:
        proc_df, raw_stats = apply_raw_spike_filter(
            seg_df,
            mode=raw_spike_filter,
            sigma=raw_sigma,
            period=raw_period,
            min_sig_strgth=min_sig_strgth,
            ukde_prob_threshold=ukde_prob_threshold,
            ukde_max_iter=ukde_max_iter,
            ukde_bulk_iqr=ukde_bulk_iqr,
            averaging_period_min=averaging_period,
        )

    fs = _infer_sampling_freq(proc_df)
    mid_ts = proc_df["TIMESTAMP"][len(proc_df) // 2]
    z_meas = meta.get_z_measurement(mid_ts)
    z_canopy = min(meta.get_z_canopy(mid_ts), 0.9 * z_meas)

    site_config = tswift.SiteConfig(
        z_measurement=z_meas,
        z_canopy=z_canopy,
        latitude=meta.latitude,
        longitude=meta.longitude,
        elevation=meta.elevation if meta.elevation > 0 else None,
        sampling_freq=fs,
        averaging_period=averaging_period,
        max_lag_seconds=max_lag_seconds,
    )

    results = tswift.process_file(proc_df, site_config)
    if not results:
        return [], raw_stats, fs, z_meas, z_canopy

    results = tswift.enrich_results_with_means(results, proc_df, site_config)
    if sensor_suite == "CSAT3_KH20":
        results = tswift.apply_spectral_corrections(
            results,
            site_config,
            kh20_instrument,
            apply_high_freq=True,
            apply_low_freq=True,
            apply_wpl=False,
            method="massman",
        )
        results = _apply_kh20_o2_and_wpl(
            results,
            proc_df,
            kh20_kw=kh20_kw,
            kh20_ko=kh20_ko,
            fallback_pressure_kpa=elev_pressure_kpa,
        )
    else:
        results = tswift.apply_spectral_corrections(
            results,
            site_config,
            irga_instrument,
            apply_high_freq=True,
            apply_low_freq=True,
            apply_wpl=True,
            method="massman",
        )
        for r in results:
            r.qc_flags["sensor_suite"] = "IRGASON"
            r.qc_flags.setdefault("LE", np.nan)
            r.qc_flags.setdefault("ET", np.nan)

    results = tswift.run_qc(results)
    return results, raw_stats, fs, z_meas, z_canopy


def _week_has_current_schema(flux_week_path: Path, spec_week_path: Path) -> bool:
    """Return True if an existing weekly flux Parquet already includes LE, ET, wind, and sigma columns."""
    if not flux_week_path.exists() or not spec_week_path.exists():
        return False
    try:
        schema = pl.read_parquet_schema(flux_week_path)
        required = (
            "LE",
            "ET",
            "ws_mean",
            "ws_max",
            "sigma_u",
            "sigma_w",
            "sigma_T",
            "sigma_co2",
            "sigma_h2o",
            "sonic_azimuth_deg",
        )
        return all(col in schema for col in required)
    except Exception:
        return False


def _process_week_worker(task: dict) -> dict:
    """Top-level worker for parallel or sequential processing of a single weekly Parquet file."""
    wf: Path = task["wf"]
    idx: int = task["idx"]
    station_name: str = task["station_name"]
    meta: StationMeta = task["meta"]
    weeks_out: Path = task["weeks_out"]
    averaging_period: float = task["averaging_period"]
    max_lag_seconds: float = task["max_lag_seconds"]
    tau_scalar: float = task["tau_scalar"]
    raw_spike_filter: str = task["raw_spike_filter"]
    min_sig_strgth: float | None = task["min_sig_strgth"]
    ukde_prob_threshold: float = task["ukde_prob_threshold"]
    ukde_max_iter: int = task["ukde_max_iter"]
    ukde_bulk_iqr: float = task["ukde_bulk_iqr"]
    raw_sigma: float = task["raw_sigma"]
    raw_period: str = task["raw_period"]
    kh20_path_cm: float = task["kh20_path_cm"]
    kh20_kw: float = task["kh20_kw"]
    kh20_ko: float = task["kh20_ko"]
    kh20_sep_x_m: float = task["kh20_sep_x_m"]
    kh20_sep_y_m: float = task["kh20_sep_y_m"]
    kh20_tau_s: float = task["kh20_tau_s"]
    kh20_min_mv: float = task["kh20_min_mv"]
    kh20_max_mv: float = task["kh20_max_mv"]
    elev_pressure_kpa: float = task["elev_pressure_kpa"]
    nldas_hourly: pl.DataFrame | None = task["nldas_hourly"]
    overwrite: bool = task["overwrite"]

    stem = wf.stem
    flux_week_path = weeks_out / f"{stem}_fluxes.parquet"
    spec_week_path = weeks_out / f"{stem}_spectra.parquet"

    # Fast resume when overwrite=False AND existing weekly file already has LE & ET columns
    if not overwrite and _week_has_current_schema(flux_week_path, spec_week_path):
        existing_df = pl.read_parquet(flux_week_path)
        n_int = len(existing_df)
        n_ok = (
            int((existing_df["interval_status"] == "ok").sum())
            if "interval_status" in existing_df.columns
            else 0
        )
        n_part = (
            int((existing_df["interval_status"] == "partial").sum())
            if "interval_status" in existing_df.columns
            else 0
        )
        n_wpl = (
            int(existing_df["wpl_status"].cast(pl.String).str.starts_with("applied").sum())
            if "wpl_status" in existing_df.columns
            else 0
        )
        mode_str = (
            str(existing_df["sensor_suite"][0])
            if "sensor_suite" in existing_df.columns and n_int > 0
            else "CACHED"
        )
        fs_val = (
            float(existing_df["sampling_freq_hz"][0])
            if "sampling_freq_hz" in existing_df.columns and n_int > 0
            else 10.0
        )
        zm_val = (
            float(existing_df["z_measurement_m"][0])
            if "z_measurement_m" in existing_df.columns and n_int > 0
            else meta.z_measurement_default
        )
        zc_val = (
            float(existing_df["z_canopy_m"][0])
            if "z_canopy_m" in existing_df.columns and n_int > 0
            else meta.z_canopy_default
        )
        return {
            "idx": idx,
            "wf_name": wf.name,
            "mode": f"{mode_str}:cached",
            "n_intervals": n_int,
            "n_ok": n_ok,
            "n_part": n_part,
            "n_wpl": n_wpl,
            "results": [],
            "resumed_from_cache": True,
            "flux_week_path": flux_week_path,
            "spec_week_path": spec_week_path,
            "raw_stats": {"diag_masked": 0, "sig_masked": 0, "spikes_masked": 0},
            "fs": fs_val,
            "z_meas": zm_val,
            "z_canopy": zc_val,
        }

    df = pl.read_parquet(wf)
    if len(df) == 0:
        return {
            "idx": idx,
            "wf_name": wf.name,
            "mode": "EMPTY",
            "n_intervals": 0,
            "n_ok": 0,
            "n_part": 0,
            "n_wpl": 0,
            "results": [],
            "resumed_from_cache": False,
            "raw_stats": {"diag_masked": 0, "sig_masked": 0, "spikes_masked": 0},
            "fs": 0.0,
            "z_meas": 0.0,
            "z_canopy": 0.0,
        }

    irga_instrument = tswift.InstrumentConfig(
        model="IRGASON",
        irga_type="open_path",
        tau_co2=tau_scalar,
        tau_h2o=tau_scalar,
    )
    kh20_instrument = tswift.InstrumentConfig(
        model="CSAT3_KH20",
        irga_type="open_path",
        sonic_path_length=DEFAULT_CSAT3_PATH_M,
        irga_path_length=kh20_path_cm / 100.0,
        sensor_separation_lateral=kh20_sep_x_m,
        sensor_separation_longitudinal=kh20_sep_y_m,
        tau_co2=kh20_tau_s,
        tau_h2o=kh20_tau_s,
    )

    week_mode = _detect_week_mode(df)
    common_kw = dict(
        averaging_period=averaging_period,
        max_lag_seconds=max_lag_seconds,
        irga_instrument=irga_instrument,
        kh20_instrument=kh20_instrument,
        raw_spike_filter=raw_spike_filter,
        min_sig_strgth=min_sig_strgth,
        ukde_prob_threshold=ukde_prob_threshold,
        ukde_max_iter=ukde_max_iter,
        ukde_bulk_iqr=ukde_bulk_iqr,
        raw_sigma=raw_sigma,
        raw_period=raw_period,
        kh20_path_cm=kh20_path_cm,
        kh20_kw=kh20_kw,
        kh20_ko=kh20_ko,
        kh20_min_mv=kh20_min_mv,
        kh20_max_mv=kh20_max_mv,
        elev_pressure_kpa=elev_pressure_kpa,
        nldas_hourly=nldas_hourly,
    )

    if week_mode == "MIXED":
        fallback_ts = df["TIMESTAMP"][0]
        irga_mask = pl.col("H2O_density").is_not_null() & ~pl.col("H2O_density").is_nan()
        df_kh20 = df.filter(~irga_mask)
        df_irga = df.filter(irga_mask)
        res_kh, st_kh, fs_kh, zm_kh, zc_kh = _process_segment(df_kh20, "CSAT3_KH20", meta, **common_kw)
        res_ir, st_ir, fs_ir, zm_ir, zc_ir = _process_segment(df_irga, "IRGASON", meta, **common_kw)
        results = sorted(res_kh + res_ir, key=lambda r: r.timestamp_start or fallback_ts)
        raw_stats = {k: st_kh[k] + st_ir[k] for k in st_kh}
        fs = fs_ir if res_ir else fs_kh
        z_meas = zm_ir if res_ir else zm_kh
        z_canopy = zc_ir if res_ir else zc_kh
    else:
        results, raw_stats, fs, z_meas, z_canopy = _process_segment(df, week_mode, meta, **common_kw)

    df = None  # release frame memory before building tabular exports
    if not results:
        return {
            "idx": idx,
            "wf_name": wf.name,
            "mode": week_mode,
            "n_intervals": 0,
            "n_ok": 0,
            "n_part": 0,
            "n_wpl": 0,
            "results": [],
            "resumed_from_cache": False,
            "raw_stats": raw_stats,
            "fs": fs,
            "z_meas": z_meas,
            "z_canopy": z_canopy,
        }

    tau_used = kh20_tau_s if week_mode == "CSAT3_KH20" else tau_scalar
    sonic_az_list = [meta.get_sonic_azimuth(r.timestamp_start) for r in results]
    flux_df = _safe_results_to_dataframe(results).with_columns(
        pl.lit(station_name).alias("station"),
        pl.lit(meta.site_id).alias("site_id"),
        pl.lit(wf.name).alias("source_week_file"),
        pl.lit(fs).alias("sampling_freq_hz"),
        pl.lit(averaging_period).alias("averaging_period_min"),
        pl.lit(max_lag_seconds).alias("max_lag_s"),
        pl.lit(tau_used).alias("tau_scalar_s"),
        pl.lit(z_meas).alias("z_measurement_m"),
        pl.lit(z_canopy).alias("z_canopy_m"),
        pl.Series("sonic_azimuth_deg", sonic_az_list, dtype=pl.Float64),
        pl.lit(float(meta.latitude)).alias("latitude_deg"),
        pl.lit(float(meta.elevation) if meta.elevation > 0 else None, dtype=pl.Float64).alias(
            "elevation_m"
        ),
    )
    spec_df = tswift.spectra_to_dataframe(results)

    # Always write when computed (either overwrite=True, missing file, or upgraded legacy schema)
    flux_df.write_parquet(flux_week_path, compression="zstd")
    spec_df.write_parquet(spec_week_path, compression="zstd")
    del flux_df, spec_df

    n_int = len(results)
    n_ok = sum(1 for r in results if r.qc_flags.get("interval_status") == "ok")
    n_part = sum(1 for r in results if r.qc_flags.get("interval_status") == "partial")
    n_wpl = sum(1 for r in results if str(r.qc_flags.get("wpl_status", "")).startswith("applied"))

    results = _compact_results_for_plots(results, max_spectral_per_week=8)

    return {
        "idx": idx,
        "wf_name": wf.name,
        "mode": week_mode,
        "n_intervals": n_int,
        "n_ok": n_ok,
        "n_part": n_part,
        "n_wpl": n_wpl,
        "results": results,
        "resumed_from_cache": False,
        "flux_week_path": flux_week_path,
        "spec_week_path": spec_week_path,
        "raw_stats": raw_stats,
        "fs": fs,
        "z_meas": z_meas,
        "z_canopy": z_canopy,
    }


def process_station(
    station_name: str,
    lumped_root: Path = LUMPED_ROOT,
    results_root: Path = RESULTS_ROOT,
    averaging_period: float = 60.0,
    max_lag_seconds: float | None = None,
    tau_scalar: float = 0.02,
    raw_spike_filter: str = "ukde_hourly",
    min_sig_strgth: float | None = 0.7,
    ukde_prob_threshold: float = 1e-4,
    ukde_max_iter: int = 3,
    ukde_bulk_iqr: float = 4.0,
    raw_sigma: float = 5.0,
    raw_period: str = "30s",
    flux_mad_threshold: float | None = None,
    kh20_path_cm: float = DEFAULT_KH20_PATH_CM,
    kh20_kw: float = DEFAULT_KH20_KW,
    kh20_ko: float = DEFAULT_KH20_KO,
    kh20_sep_x_m: float = DEFAULT_KH20_SEP_X_M,
    kh20_sep_y_m: float = DEFAULT_KH20_SEP_Y_M,
    kh20_tau_s: float = DEFAULT_KH20_TAU_S,
    kh20_min_mv: float = DEFAULT_KH20_MIN_MV,
    kh20_max_mv: float = DEFAULT_KH20_MAX_MV,
    workers: int = 1,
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
    if overwrite and max_weeks is None:
        expected_stems = {wf.stem for wf in weekly_files}
        for p in weeks_out.glob("*.parquet"):
            base = p.name.removesuffix("_fluxes.parquet").removesuffix("_spectra.parquet")
            if base not in expected_stems:
                p.unlink()

    elev_pressure_kpa = _elevation_pressure_kpa(meta.elevation)
    nldas_hourly = _load_nldas_hourly(meta.site_id)
    eff_max_lag_s = (
        float(max_lag_seconds)
        if max_lag_seconds is not None
        else STATION_MAX_LAG_SECONDS.get(station_name, 0.0)
    )

    print(f"\n=== TaylorSwift Processing: {station_name} ({meta.site_id}) ===")
    print(f"  Site: {meta.site_name} (IGBP={meta.igbp}, lat={meta.latitude:.4f}, lon={meta.longitude:.4f}, elev={meta.elevation} m)")
    print(
        f"  Averaging={averaging_period:.0f} min | max_lag={eff_max_lag_s} s | tau_irga={tau_scalar} s | "
        f"raw_spike_filter={raw_spike_filter} | flux_mad_threshold={flux_mad_threshold} | "
        f"overwrite={overwrite} | workers={workers}"
    )
    print(
        f"  KH20+CSAT3 params: path={kh20_path_cm} cm, Kw={kh20_kw}, Ko={kh20_ko}, "
        f"sep=({kh20_sep_x_m}, {kh20_sep_y_m}) m, tau={kh20_tau_s} s, P_elev={elev_pressure_kpa} kPa, "
        f"NLDAS={'loaded (' + str(len(nldas_hourly)) + ' hrs)' if nldas_hourly is not None else 'none'}"
    )
    print(
        f"  Daily crop heights loaded: {len(meta.daily_canopy_heights)} days (fallback={meta.z_canopy_default} m)"
    )
    print(
        f"  IRGASON heights: "
        f"{[(r.active_date.strftime('%Y-%m-%d') if r.active_date else 'default', r.value) for r in meta.irgason_heights]}"
    )
    print(
        f"  Sonic azimuths:  "
        f"{[(r.active_date.strftime('%Y-%m-%d') if r.active_date else 'default', r.value) for r in meta.sonic_azimuths] or [('default', meta.sonic_azimuth_default)]}"
    )
    print(f"  Weekly files to process: {len(weekly_files)}")

    tasks = [
        {
            "idx": idx,
            "wf": wf,
            "station_name": station_name,
            "meta": meta,
            "weeks_out": weeks_out,
            "averaging_period": averaging_period,
            "max_lag_seconds": eff_max_lag_s,
            "tau_scalar": tau_scalar,
            "raw_spike_filter": raw_spike_filter,
            "min_sig_strgth": min_sig_strgth,
            "ukde_prob_threshold": ukde_prob_threshold,
            "ukde_max_iter": ukde_max_iter,
            "ukde_bulk_iqr": ukde_bulk_iqr,
            "raw_sigma": raw_sigma,
            "raw_period": raw_period,
            "kh20_path_cm": kh20_path_cm,
            "kh20_kw": kh20_kw,
            "kh20_ko": kh20_ko,
            "kh20_sep_x_m": kh20_sep_x_m,
            "kh20_sep_y_m": kh20_sep_y_m,
            "kh20_tau_s": kh20_tau_s,
            "kh20_min_mv": kh20_min_mv,
            "kh20_max_mv": kh20_max_mv,
            "elev_pressure_kpa": elev_pressure_kpa,
            "nldas_hourly": nldas_hourly,
            "overwrite": overwrite,
        }
        for idx, wf in enumerate(weekly_files, 1)
    ]

    def _log_week(out: dict) -> None:
        i = out["idx"]
        wname = out["wf_name"]
        wmode = out["mode"]
        fs = out["fs"]
        n_int = out["n_intervals"]
        if n_int == 0:
            print(f"  [{i}/{len(weekly_files)}] {wname} [{wmode}]: 0 valid intervals (fs={fs} Hz)")
        else:
            print(
                f"  [{i}/{len(weekly_files)}] {wname} [{wmode}]: "
                f"{n_int} intervals (ok={out['n_ok']}, partial={out['n_part']}, wpl={out['n_wpl']}, "
                f"fs={fs} Hz, z={out['z_meas']} m, z_c={out['z_canopy']:.2f} m)"
            )

    week_outputs: list[dict] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_process_week_worker, t): t["idx"] for t in tasks}
            for fut in as_completed(futs):
                out = fut.result()
                week_outputs.append(out)
                _log_week(out)
        week_outputs.sort(key=lambda d: d["idx"])
    else:
        for t in tasks:
            out = _process_week_worker(t)
            week_outputs.append(out)
            _log_week(out)
            if t["idx"] % 10 == 0:
                gc.collect()

    all_results: list[tswift.SpectralResult] = []
    flux_frames: list[pl.DataFrame] = []
    spectra_frames: list[pl.DataFrame] = []
    total_raw_diag_masked = 0
    total_raw_sig_masked = 0
    total_raw_spikes_masked = 0
    any_resumed = False

    for out in week_outputs:
        rs = out["raw_stats"]
        total_raw_diag_masked += rs["diag_masked"]
        total_raw_sig_masked += rs["sig_masked"]
        total_raw_spikes_masked += rs["spikes_masked"]
        if out.get("resumed_from_cache"):
            any_resumed = True
        if out["n_intervals"] > 0:
            all_results.extend(out["results"])
            flux_frames.append(pl.read_parquet(out["flux_week_path"]))
            spectra_frames.append(pl.read_parquet(out["spec_week_path"]))

    if not flux_frames:
        raise RuntimeError(f"No valid intervals produced for {station_name}")

    # Drop any all-Null columns per frame before diagonal_relaxed concat, then restore energy cols
    cleaned_flux_frames = []
    for ff in flux_frames:
        keep_cols = [c for c, dt in ff.schema.items() if dt != pl.Null]
        cleaned_flux_frames.append(ff.select(keep_cols))
    combined_flux = _ensure_energy_columns(
        pl.concat(cleaned_flux_frames, how="diagonal_relaxed")
    ).sort("timestamp_start")
    combined_spec = pl.concat(spectra_frames, how="diagonal_relaxed").sort(["timestamp_start", "freq"])
    del flux_frames, spectra_frames, cleaned_flux_frames

    flux_spike_counts: dict[str, int] = {}
    if flux_mad_threshold is not None:
        combined_flux, flux_spike_counts = apply_flux_level_spike_filter(
            combined_flux, mad_threshold=flux_mad_threshold
        )
        print(f"  Flux-level MAD spike filter (threshold={flux_mad_threshold}): {flux_spike_counts}")

    flux_pq = out_dir / f"{station_name}_fluxes.parquet"
    flux_csv = out_dir / f"{station_name}_fluxes.csv"
    ameriflux_dat = out_dir / f"{station_name}_Flux_AmeriFluxFormat.dat"
    spec_pq = out_dir / f"{station_name}_spectra.parquet"

    combined_flux.write_parquet(flux_pq, compression="zstd")
    combined_flux.write_csv(flux_csv)
    tswift.results_to_ameriflux_file(combined_flux, ameriflux_dat)
    combined_spec.write_parquet(spec_pq, compression="zstd")

    if any_resumed:
        all_results = _reconstruct_plot_results_from_frames(combined_flux, combined_spec)

    saved_plots = _save_plots(station_name, meta.site_id, all_results, combined_flux, plots_dir)
    del all_results

    # Build summary stats JSON
    def _med(col: str) -> float | None:
        if col not in combined_flux.columns:
            return None
        s = combined_flux[col].drop_nulls().drop_nans()
        return round(float(s.median()), 4) if len(s) > 0 else None

    valid_le_count = (
        int(combined_flux["LE"].drop_nulls().drop_nans().len())
        if "LE" in combined_flux.columns
        else 0
    )

    status_counts = (
        combined_flux.group_by("interval_status").len().sort("interval_status").to_dicts()
        if "interval_status" in combined_flux.columns
        else []
    )
    sensor_suite_counts = (
        combined_flux.group_by("sensor_suite").len().sort("sensor_suite").to_dicts()
        if "sensor_suite" in combined_flux.columns
        else []
    )
    wpl_counts = (
        combined_flux.group_by("wpl_status").len().sort("wpl_status").to_dicts()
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
        "max_lag_seconds": eff_max_lag_s,
        "tau_scalar_s": tau_scalar,
        "kh20_config": {
            "path_cm": kh20_path_cm,
            "kw_lnmv_m3_g_cm": kh20_kw,
            "ko_lnmv_m3_g_cm": kh20_ko,
            "x_kw_lnmv_m3_g": round(kh20_path_cm * kh20_kw, 6),
            "separation_x_m": kh20_sep_x_m,
            "separation_y_m": kh20_sep_y_m,
            "tau_h2o_s": kh20_tau_s,
            "csat3_path_m": DEFAULT_CSAT3_PATH_M,
            "min_valid_mv": kh20_min_mv,
        },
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
        "valid_le_et_intervals": valid_le_count,
        "start_timestamp": str(combined_flux["timestamp_start"].min()),
        "end_timestamp": str(combined_flux["timestamp_end"].max()),
        "sensor_suite_counts": sensor_suite_counts,
        "interval_status_counts": status_counts,
        "wpl_status_counts": wpl_counts,
        "slope_class_wT_counts": slope_wT_counts,
        "medians": {
            "u_mean_ms": _med("u_mean"),
            "ustar_ms": _med("ustar"),
            "T_mean_C": _med("T_mean"),
            "sigma_u_ms": _med("sigma_u"),
            "sigma_w_ms": _med("sigma_w"),
            "sigma_T_C": _med("sigma_T"),
            "sigma_co2_mgm3": _med("sigma_co2"),
            "sigma_h2o_gm3": _med("sigma_h2o"),
            "H_raw_Wm2": _med("H"),
            "H_corrected_Wm2": _med("H_corrected"),
            "H_true_Wm2": _med("H_true"),
            "LE_Wm2": _med("LE"),
            "ET_mm_hr": _med("ET"),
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
            "ameriflux_dat": str(ameriflux_dat),
            "spectra_parquet": str(spec_pq),
            "plots": saved_plots,
        },
    }

    summary_path = out_dir / f"{station_name}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Done {station_name}: {len(combined_flux):,} intervals "
        f"(valid LE/ET={valid_le_count:,}) -> {flux_pq}"
    )
    print(f"  AmeriFlux format: {ameriflux_dat}")
    print(f"  Summary: {summary_path}")
    print(f"  Plots: {len(saved_plots)} saved in {plots_dir}")
    gc.collect()
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TaylorSwift spectral/flux workflow on weekly lumped Parquet files."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--station", nargs="+", help="One or more station folder names.")
    group.add_argument("--all", action="store_true", help="Process all registered stations.")
    parser.add_argument("--averaging-period", type=float, default=60.0, help="Minutes (default 60).")
    parser.add_argument(
        "--max-lag-seconds",
        type=float,
        default=None,
        help="Scalar cross-covariance lag search window [s] (default: station config or 0.0).",
    )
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
    parser.add_argument("--kh20-path-cm", type=float, default=DEFAULT_KH20_PATH_CM, help="KH20 path length [cm] (default 1.24).")
    parser.add_argument("--kh20-kw", type=float, default=DEFAULT_KH20_KW, help="KH20 Kw [ln(mV) m^3 g^-1 cm^-1] (default -0.147).")
    parser.add_argument("--kh20-ko", type=float, default=DEFAULT_KH20_KO, help="KH20 Ko [ln(mV) m^3 g^-1 cm^-1] (default -0.0045).")
    parser.add_argument("--kh20-sep-x", type=float, default=DEFAULT_KH20_SEP_X_M, help="KH20 lateral x separation [m] (default 0.15).")
    parser.add_argument("--kh20-sep-y", type=float, default=DEFAULT_KH20_SEP_Y_M, help="KH20 longitudinal y separation [m] (default 0.15).")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes across weekly files (default 1).")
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
            max_lag_seconds=args.max_lag_seconds,
            tau_scalar=args.tau_scalar,
            raw_spike_filter=args.raw_spike_filter,
            min_sig_strgth=min_sig,
            ukde_prob_threshold=args.ukde_prob,
            ukde_max_iter=args.ukde_iter,
            ukde_bulk_iqr=args.ukde_iqr,
            raw_sigma=args.raw_sigma,
            raw_period=args.raw_period,
            flux_mad_threshold=mad_thresh,
            kh20_path_cm=args.kh20_path_cm,
            kh20_kw=args.kh20_kw,
            kh20_ko=args.kh20_ko,
            kh20_sep_x_m=args.kh20_sep_x,
            kh20_sep_y_m=args.kh20_sep_y,
            workers=max(1, args.workers),
            overwrite=args.overwrite,
            max_weeks=args.max_weeks,
        )


if __name__ == "__main__":
    main()
