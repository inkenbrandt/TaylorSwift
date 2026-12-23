"""
_ameriflux.py — AmeriFlux / Campbell EasyFlux ``Flux_AmeriFluxFormat`` export.

Builds the 42 flux-relevant columns matching Campbell Scientific's
``Flux_AmeriFluxFormat`` table (AmeriFlux variable names, units, sign
conventions, ``YYYYMMDDHHMM`` timestamps, Foken et al. 2004 1–9 ``*_SSITC_TEST``
quality flags, and Kljun 2004 / Kormann & Meixner 2001 footprint fetch).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy.special import gammaincinv

from .constants import G0, K_VON_KARMAN, MOLAR_MASS, R_SPECIFIC, T_ZERO_C
from .thermo import (
    calc_E,
    calc_Es,
    calc_Td_dewpoint,
    calc_Tsa_sonic_temp,
    convert_KtoC,
    latent_heat_to_et,
    latent_heat_vaporization,
)

if TYPE_CHECKING:
    from .config import SiteConfig
    from .results import SpectralResult

AMERIFLUX_FLUX_COLUMNS: tuple[str, ...] = (
    "TIMESTAMP_START",
    "TIMESTAMP_END",
    "CO2",
    "CO2_SIGMA",
    "H2O",
    "H2O_SIGMA",
    "FC",
    "FC_SSITC_TEST",
    "LE",
    "LE_SSITC_TEST",
    "ET",
    "ET_SSITC_TEST",
    "H",
    "H_SSITC_TEST",
    "FETCH_MAX",
    "FETCH_90",
    "FETCH_55",
    "FETCH_40",
    "WD",
    "WS",
    "WS_MAX",
    "USTAR",
    "ZL",
    "TAU",
    "TAU_SSITC_TEST",
    "MO_LENGTH",
    "U",
    "U_SIGMA",
    "V",
    "V_SIGMA",
    "W",
    "W_SIGMA",
    "PA",
    "TA_1_1_1",
    "RH_1_1_1",
    "T_DP_1_1_1",
    "VPD",
    "T_SONIC",
    "T_SONIC_SIGMA",
    "PBLH",
    "CO2_sig_strgth_Min",
    "H2O_sig_strgth_Min",
)

_INT_COLS: frozenset[str] = frozenset(
    {
        "TIMESTAMP_START",
        "TIMESTAMP_END",
        "FC_SSITC_TEST",
        "LE_SSITC_TEST",
        "ET_SSITC_TEST",
        "H_SSITC_TEST",
        "TAU_SSITC_TEST",
    }
)

# Precomputed Kljun et al. (2004) universal footprint quantile ratios relative
# to X*_max (b = 3.63, d/c = -0.394).
_KLJUN_R90 = 2.78706
_KLJUN_R55 = 1.42585
_KLJUN_R40 = 1.07878

_MD_OVER_MCO2 = MOLAR_MASS["air_dry"] / MOLAR_MASS["co2"]  # 0.028964 / 0.044010
_MD_OVER_MH2O = MOLAR_MASS["air_dry"] / MOLAR_MASS["h2o"]  # 0.028964 / 0.018015
_MG_CO2_TO_UMOL = 1.0 / MOLAR_MASS["co2"]  # (1e-6 kg / 0.044010 kg mol-1) * 1e6 = 22.7221 umol / mg CO2
_RD = R_SPECIFIC["dry_air"]


def _is_fin(val: Any) -> bool:
    if val is None or isinstance(val, (bool, str)):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fval(row: dict[str, Any], key: str) -> float:
    val = row.get(key)
    if val is None or isinstance(val, (bool, str)):
        return math.nan
    try:
        f = float(val)
        return f if math.isfinite(f) else math.nan
    except (TypeError, ValueError):
        return math.nan


def _format_ts_int(ts: Any) -> int | None:
    if ts is None:
        return None
    if isinstance(ts, (int, np.integer)):
        return int(ts)
    if isinstance(ts, datetime):
        return int(ts.strftime("%Y%m%d%H%M"))
    if isinstance(ts, str):
        s = ts.strip()
        if len(s) == 12 and s.isdigit():
            return int(s)
        dt = datetime.fromisoformat(s)
        return int(dt.strftime("%Y%m%d%H%M"))
    return None


def _rel_diff_to_class_9(diff: float) -> int:
    """Foken et al. (2004) 9-level relative-deviation bin."""
    if not math.isfinite(diff) or diff < 0.0:
        return 9
    if diff <= 0.15:
        return 1
    if diff <= 0.30:
        return 2
    if diff <= 0.50:
        return 3
    if diff <= 0.75:
        return 4
    if diff <= 1.00:
        return 5
    if diff <= 2.50:
        return 6
    if diff <= 5.00:
        return 7
    if diff <= 10.00:
        return 8
    return 9


def _combine_foken_ssitc(ss_class: int, itc_class: int, wind_class: int) -> int:
    """Foken et al. (2004) Table 9.5 combination matrix + sonic wind sector."""
    if ss_class == 1 and itc_class <= 2:
        combined = 1
    elif ss_class == 2 and itc_class <= 2:
        combined = 2
    elif ss_class <= 2 and itc_class <= 4:
        combined = 3
    elif ss_class <= 4 and itc_class <= 2:
        combined = 4
    elif ss_class <= 4 and itc_class <= 5:
        combined = 5
    elif ss_class == 5 and itc_class <= 5:
        combined = 6
    elif ss_class <= 6 and itc_class <= 6:
        combined = 7
    elif ss_class <= 8 and itc_class <= 8:
        combined = 8
    else:
        combined = 9
    return max(combined, wind_class)


def _sonic_sector_class(rel_wind_dir: float) -> int:
    """CSAT3/IRGASON rear-boom flow-distortion quality class."""
    if not math.isfinite(rel_wind_dir):
        return 9
    ang = rel_wind_dir % 360.0
    if 170.0 <= ang <= 190.0:
        return 9
    if (150.0 <= ang < 170.0) or (190.0 < ang <= 210.0):
        return 7
    return 1


def _itc_classes(
    zl: float,
    ustar: float,
    sigma_w: float,
    sigma_t: float,
    cov_wt: float,
    latitude_deg: float,
) -> tuple[int, int]:
    """Return (itc_class_w, itc_class_T) following Foken et al. (2004)."""
    if not (math.isfinite(zl) and math.isfinite(ustar) and ustar > 1e-4 and math.isfinite(sigma_w)):
        return 9, 9

    meas_w = sigma_w / ustar
    if zl < -0.032:
        mod_w = 2.00 * (abs(zl) ** 0.125)
    elif zl <= 0.0:
        mod_w = 1.3
    elif zl <= 0.4:
        f_cor = max(abs(2.0 * 7.2921e-5 * math.sin(math.radians(latitude_deg))), 1e-4)
        mod_w = max(0.5, 0.21 * math.log(f_cor / ustar) + 3.1)
    else:
        # Strongly stable (z/L > 0.4): similarity breakdown -> poor ITC class
        return 8 if zl <= 1.0 else 9, 8 if zl <= 1.0 else 9

    itc_w = _rel_diff_to_class_9(abs(meas_w - mod_w) / mod_w) if mod_w > 0 else 9

    # Temperature ITC applies under non-neutral stratification; near neutral use itc_w.
    if abs(zl) <= 0.032 or not (math.isfinite(sigma_t) and math.isfinite(cov_wt)):
        return itc_w, itc_w
    t_star = abs(cov_wt) / ustar
    if t_star <= 1e-4:
        return itc_w, itc_w
    meas_t = sigma_t / t_star
    if zl < -1.0:
        mod_t = abs(zl) ** (-1.0 / 3.0)
    elif zl < -0.0625:
        mod_t = 1.00 * (abs(zl) ** (-1.0 / 3.0))
    elif zl < -0.032:
        mod_t = 0.50 * (abs(zl) ** (-0.5))
    else:
        mod_t = 1.40 * (zl ** (-0.25))
    itc_t = _rel_diff_to_class_9(abs(meas_t - mod_t) / mod_t) if mod_t > 0 else 9
    return max(itc_w, 1), max(itc_w, itc_t)


def _estimate_pblh(mo_length: float) -> float:
    """Piecewise stability-dependent PBL height [m] (Kljun et al. 2004 Appendix B / EasyFlux)."""
    if not math.isfinite(mo_length) or abs(mo_length) >= 1000.0:
        return 1000.0
    if mo_length < 0.0:
        if mo_length <= -650.0:
            return 1000.0 + 200.0 * (mo_length + 1000.0) / 350.0
        if mo_length <= -30.0:
            return 1200.0 + 300.0 * (mo_length + 650.0) / 620.0
        return 2100.0 + 20.0 * mo_length
    if mo_length <= 130.0:
        return 108.69565217 + (100.0 / 92.0) * mo_length
    return 250.0 + (550.0 / 870.0) * (mo_length - 130.0)


def _compute_footprint(
    z_eff: float,
    z_canopy: float,
    z0_override: float | None,
    ustar: float,
    mo_length: float,
    sigma_w: float,
    u_mean: float,
    pblh: float,
) -> tuple[float, float, float, float]:
    """Footprint fetch distances (FETCH_MAX, FETCH_90, FETCH_55, FETCH_40) [m].

    Uses Kljun et al. (2004) when ``ustar >= 0.2`` and ``-2000 <= L <= 200``,
    falling back to Kormann & Meixner (2001) otherwise (matching Campbell EasyFlux).
    """
    nan4 = (math.nan, math.nan, math.nan, math.nan)
    if not (
        math.isfinite(z_eff)
        and z_eff > 0.05
        and math.isfinite(ustar)
        and ustar > 1e-3
        and math.isfinite(mo_length)
        and mo_length != 0.0
        and math.isfinite(u_mean)
        and u_mean > 0.05
        and math.isfinite(pblh)
        and pblh > z_eff
    ):
        return nan4

    if (
        ustar >= 0.2
        and -2000.0 <= mo_length <= 200.0
        and math.isfinite(sigma_w)
        and sigma_w > 1e-4
    ):
        # EasyFlux convention: roughness z0 = 0.15 * h_canopy when not explicit
        z0_ef = (
            float(z0_override)
            if (z0_override is not None and math.isfinite(z0_override) and z0_override > 0.0)
            else max(1e-4, 0.15 * max(z_canopy, 0.01))
        )
        z0_ef = min(max(z0_ef, 1e-4), 0.5 * z_eff)
        x_star_max = max(1.0, -4.277 * math.log(z0_ef) + 9.522)
        scale = z_eff * ((sigma_w / ustar) ** (-0.8)) / max(0.05, 1.0 - z_eff / pblh)
        f_max = x_star_max * scale
        return (
            f_max,
            f_max * _KLJUN_R90,
            f_max * _KLJUN_R55,
            f_max * _KLJUN_R40,
        )

    # Kormann & Meixner (2001) analytical power-law footprint model
    zeta = min(max(z_eff / mo_length, -10.0), 20.0)
    if zeta >= 0.0:
        phi_m = 1.0 + 5.0 * zeta
        phi_c = 1.0 + 5.0 * zeta
        n_exp = 1.0 / (1.0 + 5.0 * zeta)
    else:
        phi_m = (1.0 - 16.0 * zeta) ** (-0.25)
        phi_c = (1.0 - 16.0 * zeta) ** (-0.5)
        n_exp = (1.0 - 24.0 * zeta) / (1.0 - 16.0 * zeta)

    m_exp = (ustar / (K_VON_KARMAN * u_mean)) * phi_m
    r_shape = 2.0 + m_exp - n_exp
    if r_shape <= 0.05 or (1.0 + m_exp) <= 0.0:
        return nan4
    mu = (1.0 + m_exp) / r_shape
    edd_diff_over_zm = (K_VON_KARMAN * ustar) / phi_c
    if edd_diff_over_zm <= 1e-12:
        return nan4
    xi = (u_mean * z_eff) / ((r_shape**2) * edd_diff_over_zm)
    if not math.isfinite(xi) or xi <= 0.0:
        return nan4

    q10 = float(gammaincinv(mu, 0.10))
    q45 = float(gammaincinv(mu, 0.45))
    q60 = float(gammaincinv(mu, 0.60))
    f_max = xi / (1.0 + mu)
    f_90 = xi / q10 if q10 > 1e-12 else math.nan
    f_55 = xi / q45 if q45 > 1e-12 else math.nan
    f_40 = xi / q60 if q60 > 1e-12 else math.nan
    return (f_max, f_90, f_55, f_40)


def results_to_ameriflux_dataframe(
    results: Sequence[SpectralResult] | pl.DataFrame,
    site_config: SiteConfig | None = None,
    *,
    sonic_azimuth: float = 0.0,
) -> pl.DataFrame:
    """
    Build an AmeriFlux-formatted Polars DataFrame of the 42 flux-relevant fields.

    Matches the column names, ordering, units, ``YYYYMMDDHHMM`` integer
    timestamps, and Foken et al. (2004) 1–9 ``*_SSITC_TEST`` quality flags of
    Campbell Scientific's ``Flux_AmeriFluxFormat`` table.

    Parameters
    ----------
    results : Sequence[SpectralResult] or pl.DataFrame
        Either a list of :class:`~TaylorSwift.results.SpectralResult` (after
        :func:`~TaylorSwift.corrections.enrich_results_with_means` and
        :func:`~TaylorSwift.corrections.apply_spectral_corrections`) or an
        interval table produced by :func:`~TaylorSwift.results.results_to_dataframe`.
    site_config : SiteConfig, optional
        Station configuration supplying ``z_measurement``, ``z_canopy``, ``z0``,
        ``latitude``, and ``elevation`` defaults when per-row metadata columns
        are absent from *results*.
    sonic_azimuth : float, default 0.0
        Compass azimuth [degrees clockwise from North] of the sonic anemometer,
        overridden row-by-row if a ``sonic_azimuth_deg`` column is present.

    Returns
    -------
    pl.DataFrame
        One row per averaging interval with schema matching
        :data:`AMERIFLUX_FLUX_COLUMNS` (``Int64`` timestamps & SSITC flags,
        ``Float64`` physical quantities, ``null`` where unavailable).
    """
    from .results import results_to_dataframe

    src_df = (
        results
        if isinstance(results, pl.DataFrame)
        else results_to_dataframe(results, include_qc=True)
    )

    schema: dict[str, Any] = {
        col: (pl.Int64 if col in _INT_COLS else pl.Float64)
        for col in AMERIFLUX_FLUX_COLUMNS
    }
    if len(src_df) == 0:
        return pl.DataFrame(schema=schema)

    default_z_meas = site_config.z_measurement if site_config is not None else 3.0
    default_z_can = site_config.z_canopy if site_config is not None else 0.3
    default_d = site_config.d if site_config is not None else None
    default_z0 = site_config.z0 if site_config is not None else None
    default_lat = site_config.latitude if site_config is not None else 40.0
    default_p_kpa = (
        site_config.elevation_pressure_kpa if site_config is not None else 101.325
    )

    out_rows: list[dict[str, Any]] = []
    for row in src_df.iter_rows(named=True):
        ts_start = _format_ts_int(row.get("timestamp_start"))
        ts_end = _format_ts_int(row.get("timestamp_end"))

        z_meas = _fval(row, "z_measurement_m")
        if not math.isfinite(z_meas):
            z_meas = default_z_meas
        row_z_can = _fval(row, "z_canopy_m")
        if math.isfinite(row_z_can):
            z_can = row_z_can
            d_disp = (2.0 / 3.0) * z_can
            z0_row = None
        else:
            z_can = default_z_can
            d_disp = default_d if default_d is not None else (2.0 / 3.0) * z_can
            z0_row = default_z0
        z_eff = max(0.05, z_meas - d_disp)
        lat_deg = _fval(row, "latitude_deg")
        if not math.isfinite(lat_deg):
            lat_deg = default_lat
        az_deg = _fval(row, "sonic_azimuth_deg")
        if not math.isfinite(az_deg):
            az_deg = float(sonic_azimuth)

        u_mean = _fval(row, "u_mean")
        wind_valid = math.isfinite(u_mean) and row.get("interval_status") != "invalid_wind"

        # Barometric pressure [kPa]
        p_meas = _fval(row, "P_mean")
        p_wpl = _fval(row, "wpl_pressure_kpa")
        if math.isfinite(p_meas) and 50.0 <= p_meas <= 115.0:
            pa_kpa = p_meas
            pa_out: float | None = p_meas
        elif math.isfinite(p_wpl) and 50.0 <= p_wpl <= 115.0:
            pa_kpa = p_wpl
            pa_out = p_wpl
        else:
            elev_m = _fval(row, "elevation_m")
            pa_kpa = (
                101.325 * (1.0 - 2.25577e-5 * max(0.0, elev_m)) ** 5.25588
                if math.isfinite(elev_m)
                else default_p_kpa
            )
            pa_out = pa_kpa if wind_valid else None

        t_sonic = _fval(row, "T_mean")
        sigma_t = _fval(row, "sigma_T")
        co2_mean = _fval(row, "co2_mean")
        sigma_co2 = _fval(row, "sigma_co2")
        h2o_mean = _fval(row, "h2o_mean")
        sigma_h2o = _fval(row, "sigma_h2o")
        ta_probe = _fval(row, "ta_probe_mean")
        rh_probe = _fval(row, "rh_probe_mean")
        tsa_adj_c = _fval(row, "Ta_sonic_adj_C")

        # Moist/dry air thermodynamics
        ea_pa = math.nan
        rho_d = math.nan
        rho_moist = math.nan
        tsa_k = math.nan

        if math.isfinite(t_sonic) and (t_sonic + T_ZERO_C) > 0.0:
            ts_k = t_sonic + T_ZERO_C
            p_pa = pa_kpa * 1000.0
            if math.isfinite(h2o_mean) and 0.0 <= h2o_mean <= 60.0:
                pv = h2o_mean * 1e-3
                tsa_k = (
                    tsa_adj_c + T_ZERO_C
                    if math.isfinite(tsa_adj_c)
                    else float(calc_Tsa_sonic_temp(ts_k, p_pa, pv))
                )
                if tsa_k > 0.0:
                    ea_pa = float(calc_E(pv, tsa_k))
                    rho_d = (p_pa - ea_pa) / (_RD * tsa_k)
                    if rho_d > 0.0:
                        rho_moist = rho_d + pv
            else:
                tsa_k = ts_k
                if math.isfinite(ta_probe) and math.isfinite(rh_probe):
                    es_pr = float(calc_Es(ta_probe + T_ZERO_C))
                    ea_pa = min(max(rh_probe, 0.0), 100.0) / 100.0 * es_pr
                    rho_d = (p_pa - ea_pa) / (_RD * ts_k)
                    pv_est = ea_pa / (R_SPECIFIC["water_vapor"] * ts_k)
                    rho_moist = rho_d + pv_est if rho_d > 0.0 else math.nan
                else:
                    rho_d = p_pa / (_RD * ts_k)
                    rho_moist = rho_d

        # Gas dry-air mole fractions: CO2 [umol mol-1], H2O [mmol mol-1]
        co2_ppm = (
            co2_mean * (_MD_OVER_MCO2 / rho_d)
            if (math.isfinite(co2_mean) and co2_mean >= 0.0 and math.isfinite(rho_d) and rho_d > 0.0)
            else math.nan
        )
        co2_sigma_ppm = (
            sigma_co2 * (_MD_OVER_MCO2 / rho_d)
            if (math.isfinite(sigma_co2) and sigma_co2 >= 0.0 and math.isfinite(rho_d) and rho_d > 0.0)
            else math.nan
        )
        h2o_mmol = (
            h2o_mean * (_MD_OVER_MH2O / rho_d)
            if (math.isfinite(h2o_mean) and h2o_mean >= 0.0 and math.isfinite(rho_d) and rho_d > 0.0)
            else math.nan
        )
        h2o_sigma_mmol = (
            sigma_h2o * (_MD_OVER_MH2O / rho_d)
            if (math.isfinite(sigma_h2o) and sigma_h2o >= 0.0 and math.isfinite(rho_d) and rho_d > 0.0)
            else math.nan
        )

        # Corrected fluxes: FC [umol m-2 s-1], LE [W m-2], ET [mm hr-1], H [W m-2]
        wpl_fc = _fval(row, "wpl_Fc")
        fc_umol = wpl_fc * _MG_CO2_TO_UMOL if math.isfinite(wpl_fc) else math.nan

        le_wm2 = _fval(row, "LE")
        if not math.isfinite(le_wm2):
            wpl_fe = _fval(row, "wpl_Fe")
            if math.isfinite(wpl_fe) and math.isfinite(tsa_k):
                le_wm2 = wpl_fe * 1e-3 * float(latent_heat_vaporization(tsa_k))

        et_mmhr = _fval(row, "ET")
        if not math.isfinite(et_mmhr) and math.isfinite(le_wm2) and math.isfinite(tsa_k):
            et_mmhr = float(latent_heat_to_et(le_wm2, float(convert_KtoC(tsa_k))))

        h_wm2 = _fval(row, "H_true")
        if not math.isfinite(h_wm2):
            h_wm2 = _fval(row, "H_corrected")
        if not math.isfinite(h_wm2):
            h_wm2 = _fval(row, "H")

        # Spectrally corrected u*, momentum flux TAU, MO_LENGTH, and ZL
        ustar_raw = _fval(row, "ustar")
        cf_wu = _fval(row, "cf_wu")
        ustar_corr = (
            ustar_raw * math.sqrt(cf_wu)
            if (math.isfinite(ustar_raw) and math.isfinite(cf_wu) and cf_wu > 0.0)
            else ustar_raw
        )
        tau_pa = (
            rho_moist * (ustar_corr**2)
            if (math.isfinite(rho_moist) and rho_moist > 0.0 and math.isfinite(ustar_corr))
            else math.nan
        )

        cov_wt_corr = _fval(row, "cov_wT_corrected")
        if not math.isfinite(cov_wt_corr):
            cov_wt_corr = _fval(row, "cov_wT")
        if (
            math.isfinite(ustar_corr)
            and ustar_corr > 0.01
            and math.isfinite(cov_wt_corr)
            and abs(cov_wt_corr) > 1e-10
            and math.isfinite(t_sonic)
        ):
            mo_len = -((ustar_corr**3) * (t_sonic + T_ZERO_C)) / (
                K_VON_KARMAN * G0 * cov_wt_corr
            )
        else:
            mo_len = _fval(row, "L")
        zl_val = (
            z_eff / mo_len
            if (math.isfinite(mo_len) and abs(mo_len) > 1e-6)
            else math.nan
        )

        # Wind components, compass WD, WS, WS_MAX
        rel_wd = _fval(row, "wind_dir")
        wd_deg = (az_deg - rel_wd) % 360.0 if (wind_valid and math.isfinite(rel_wd)) else math.nan
        u_sigma = _fval(row, "sigma_u")
        v_sigma = _fval(row, "sigma_v")
        w_sigma = _fval(row, "sigma_w")
        ws_val = _fval(row, "ws_mean")
        if not math.isfinite(ws_val) and wind_valid and math.isfinite(v_sigma):
            ws_val = math.hypot(u_mean, v_sigma)
        ws_max = _fval(row, "ws_max")

        # Ambient TA_1_1_1, RH_1_1_1, T_DP_1_1_1, and VPD [hPa]
        tsa_c = float(convert_KtoC(tsa_k)) if math.isfinite(tsa_k) else math.nan
        ta_out = ta_probe if math.isfinite(ta_probe) else tsa_c
        if math.isfinite(rh_probe):
            rh_out = rh_probe
        elif math.isfinite(ea_pa) and math.isfinite(ta_out):
            es_ta = float(calc_Es(ta_out + T_ZERO_C))
            rh_out = min(max(100.0 * ea_pa / es_ta, 0.0), 100.0) if es_ta > 0 else math.nan
        else:
            rh_out = math.nan

        tdp_c = (
            float(convert_KtoC(calc_Td_dewpoint(ea_pa)))
            if (math.isfinite(ea_pa) and ea_pa > 0.0)
            else math.nan
        )
        vpd_hpa = (
            max(0.0, (float(calc_Es(tsa_k)) - ea_pa) / 100.0)
            if (math.isfinite(tsa_k) and math.isfinite(ea_pa))
            else math.nan
        )

        # Foken et al. (2004) 1–9 SSITC flags
        wind_cls = _sonic_sector_class(rel_wd) if wind_valid else 9
        itc_w_cls, itc_t_cls = _itc_classes(
            zl_val, ustar_corr, w_sigma, sigma_t, cov_wt_corr, lat_deg
        )
        rn_uw = _fval(row, "rn_uw")
        rn_wt = _fval(row, "rn_wT")
        rn_wc = _fval(row, "rn_wCO2")
        rn_wq = _fval(row, "rn_wH2O")

        tau_ssitc = (
            _combine_foken_ssitc(_rel_diff_to_class_9(rn_uw), itc_w_cls, wind_cls)
            if math.isfinite(tau_pa)
            else None
        )
        h_ssitc = (
            _combine_foken_ssitc(_rel_diff_to_class_9(rn_wt), itc_t_cls, wind_cls)
            if math.isfinite(h_wm2)
            else None
        )
        fc_ssitc = (
            _combine_foken_ssitc(_rel_diff_to_class_9(rn_wc), itc_w_cls, wind_cls)
            if math.isfinite(fc_umol)
            else None
        )
        le_ssitc = (
            _combine_foken_ssitc(_rel_diff_to_class_9(rn_wq), itc_w_cls, wind_cls)
            if math.isfinite(le_wm2)
            else None
        )
        et_ssitc = le_ssitc if math.isfinite(et_mmhr) else None

        # PBLH and footprint fetch distances [m]
        pblh_m = _estimate_pblh(mo_len) if wind_valid and math.isfinite(mo_len) else math.nan
        f_max, f_90, f_55, f_40 = (
            _compute_footprint(
                z_eff,
                z_can,
                z0_row,
                ustar_corr,
                mo_len,
                w_sigma,
                u_mean,
                pblh_m,
            )
            if wind_valid
            else (math.nan, math.nan, math.nan, math.nan)
        )

        co2_sig_min = _fval(row, "co2_sig_strgth_min")
        h2o_sig_min = _fval(row, "h2o_sig_strgth_min")

        def _num_or_none(x: float) -> float | None:
            return float(x) if math.isfinite(x) else None

        out_rows.append(
            {
                "TIMESTAMP_START": ts_start,
                "TIMESTAMP_END": ts_end,
                "CO2": _num_or_none(co2_ppm),
                "CO2_SIGMA": _num_or_none(co2_sigma_ppm),
                "H2O": _num_or_none(h2o_mmol),
                "H2O_SIGMA": _num_or_none(h2o_sigma_mmol),
                "FC": _num_or_none(fc_umol),
                "FC_SSITC_TEST": fc_ssitc,
                "LE": _num_or_none(le_wm2),
                "LE_SSITC_TEST": le_ssitc,
                "ET": _num_or_none(et_mmhr),
                "ET_SSITC_TEST": et_ssitc,
                "H": _num_or_none(h_wm2),
                "H_SSITC_TEST": h_ssitc,
                "FETCH_MAX": _num_or_none(f_max),
                "FETCH_90": _num_or_none(f_90),
                "FETCH_55": _num_or_none(f_55),
                "FETCH_40": _num_or_none(f_40),
                "WD": _num_or_none(wd_deg),
                "WS": _num_or_none(ws_val),
                "WS_MAX": _num_or_none(ws_max),
                "USTAR": _num_or_none(ustar_corr),
                "ZL": _num_or_none(zl_val),
                "TAU": _num_or_none(tau_pa),
                "TAU_SSITC_TEST": tau_ssitc,
                "MO_LENGTH": _num_or_none(mo_len),
                "U": _num_or_none(u_mean) if wind_valid else None,
                "U_SIGMA": _num_or_none(u_sigma),
                "V": 0.0 if wind_valid else None,
                "V_SIGMA": _num_or_none(v_sigma),
                "W": 0.0 if wind_valid else None,
                "W_SIGMA": _num_or_none(w_sigma),
                "PA": pa_out,
                "TA_1_1_1": _num_or_none(ta_out),
                "RH_1_1_1": _num_or_none(rh_out),
                "T_DP_1_1_1": _num_or_none(tdp_c),
                "VPD": _num_or_none(vpd_hpa),
                "T_SONIC": _num_or_none(t_sonic),
                "T_SONIC_SIGMA": _num_or_none(sigma_t),
                "PBLH": _num_or_none(pblh_m),
                "CO2_sig_strgth_Min": _num_or_none(co2_sig_min),
                "H2O_sig_strgth_Min": _num_or_none(h2o_sig_min),
            }
        )

    return pl.DataFrame(out_rows, schema=schema)


def results_to_ameriflux_file(
    results: Sequence[SpectralResult] | pl.DataFrame,
    path: str | Path,
    site_config: SiteConfig | None = None,
    *,
    sonic_azimuth: float = 0.0,
    missing_sentinel: str = "-9999",
) -> pl.DataFrame:
    """
    Write an AmeriFlux ``Flux_AmeriFluxFormat`` file (quoted header, ``-9999`` missing).

    Formats line 1 as comma-separated double-quoted AmeriFlux variable names
    (``"TIMESTAMP_START","TIMESTAMP_END",...``), ``YYYYMMDDHHMM`` integer
    timestamps, integer ``1``–``9`` ``*_SSITC_TEST`` flags, ``%.7g`` float values,
    and ``-9999`` for missing values — matching Campbell EasyFlux's
    ``*_Flux_AmeriFluxFormat_*.dat`` output.

    Returns the underlying Polars DataFrame (with ``null`` for missing entries).
    """
    df = results_to_ameriflux_dataframe(
        results,
        site_config=site_config,
        sonic_azimuth=sonic_azimuth,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header = ",".join(f'"{col}"' for col in AMERIFLUX_FLUX_COLUMNS)
    lines = [header]
    for row in df.iter_rows():
        formatted: list[str] = []
        for col, val in zip(AMERIFLUX_FLUX_COLUMNS, row, strict=True):
            if val is None:
                formatted.append(missing_sentinel)
            elif col in _INT_COLS:
                formatted.append(str(int(val)))
            else:
                f = float(val)
                if not math.isfinite(f):
                    formatted.append(missing_sentinel)
                elif f == 0.0:
                    formatted.append("0")
                else:
                    formatted.append(f"{f:.7g}")
        lines.append(",".join(formatted))

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df
