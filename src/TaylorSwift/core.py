"""
core.py — FFT-based (co)spectral computation for eddy covariance data.

Implements the standard micrometeorological workflow:
  1. Extract averaging windows (default 30 min)
  2. Linear detrend each window
  3. Double-rotation coordinate alignment (mean v = 0, mean w = 0)
  4. Compute cross-spectral density via FFT
  5. Logarithmic frequency binning (block averaging in log-space)
  6. Normalize following Kaimal et al. (1972) conventions

References
----------
Kaimal, J.C. et al. (1972). Spectral characteristics of surface-layer
    turbulence. Quart. J. Roy. Meteor. Soc., 98, 563–589.
Moraes, O.L.L. et al. (2008). Comparing spectra and cospectra of turbulence
    over different surface boundary conditions. Physica A, 387, 4927–4939.
Stull, R.B. (1988). An Introduction to Boundary Layer Meteorology. Kluwer.
"""

from datetime import timedelta

import numpy as np
import polars as pl

from ._signal_utils import detrend_linear
from .config import SiteConfig
from .constants import G0, K_VON_KARMAN, T_ZERO_C
from .cospectra import (
    _apply_log_bin,
    _prepare_log_bin,
    _scale_one_sided,
)
from .cospectra import log_bin as log_bin
from .covariance import calc_max_covariance
from .results import SpectralResult
from .rotations import rotate_wind
from .screening import ScreeningConfig, vickers_mahrt_screen

_DEFAULT_LOG_BIN = log_bin


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _validate_bins(bins_per_decade):
    if (
        isinstance(bins_per_decade, (bool, np.bool_))
        or not isinstance(bins_per_decade, (int, np.integer))
        or bins_per_decade <= 0
    ):
        raise ValueError("bins_per_decade must be a positive integer")


def _detrend_linear(arr: np.ndarray) -> np.ndarray:
    """NaN-safe linear detrend of a 1-D array."""
    return detrend_linear(arr)


def _shift_zero_padded(arr: np.ndarray, lag_k: int) -> np.ndarray:
    """Align scalar fluctuations ``s`` with ``w`` for lag ``k`` maximizing ``cov(w[t+k], s[t])``."""
    if lag_k == 0:
        return arr
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if lag_k > 0:
        # w[lag_k:] pairs with arr[:n - lag_k] -> place arr[:n - lag_k] at out[lag_k:]
        out[lag_k:] = arr[: n - lag_k]
    else:
        k = -lag_k
        # w[:n - k] pairs with arr[k:] -> place arr[k:] at out[:n - k]
        out[: n - k] = arr[k:]
    return out


# ---------------------------------------------------------------------------
# Process a single averaging interval
# ---------------------------------------------------------------------------
def process_interval(
    u_raw: np.ndarray,
    v_raw: np.ndarray,
    w_raw: np.ndarray,
    T_sonic: np.ndarray,
    co2: np.ndarray,
    h2o: np.ndarray,
    config: SiteConfig,
    timestamp_start=None,
    timestamp_end=None,
    bins_per_decade: int = 20,
    screening_config: ScreeningConfig | None = None,
) -> SpectralResult:
    """
    Full cospectral analysis for one averaging interval.

    Steps: raw-data screening → NaN screen → double rotation → detrend → FFT
    cospectra → log-bin → normalise → compute turbulence statistics.

    Vickers & Mahrt (1997) raw-data screening runs first on the raw signals and
    records diagnostic flags (spike counts, amplitude resolution, dropouts,
    absolute limits, skewness/kurtosis) into ``qc_flags`` under ``vm97_*`` keys;
    it is *diagnostic only* and never discards the interval on its own.
    Inputs are copied and must be equal-length, one-dimensional arrays with
    at least four samples (two positive FFT frequencies after detrending).
    NaN and infinity count as missing. SiteConfig controls finite fractions,
    gap duration and endpoint filling. Invalid wind yields empty spectra;
    invalid scalars yield NaN products aligned to the wind frequency grid.
    ``qc_flags`` records ``{channel}_status``, ``{channel}_finite_fraction``
    and ``interval_status``. Invalid shapes, sizes or settings raise ValueError.

    Parameters
    ----------
    u_raw, v_raw, w_raw : array-like
        Wind components [m/s].
    T_sonic : array-like
        Sonic temperature [°C].
    co2 : array-like
        CO₂ density [mg m⁻³].
    h2o : array-like
        H₂O density [g m⁻³].
    config : SiteConfig
        Station metadata.
    timestamp_start, timestamp_end : optional
        Timestamps bounding the interval.
    bins_per_decade : int
        Log-binning resolution.
    screening_config : ScreeningConfig, optional
        Thresholds for the Vickers & Mahrt raw-data screening.  Defaults to
        :class:`~TaylorSwift.screening.ScreeningConfig` (screening on); pass
        ``ScreeningConfig(enabled=False)`` to skip it.

    Returns
    -------
    SpectralResult
    """
    config.validate()
    _validate_bins(bins_per_decade)
    fs = config.sampling_freq
    z = config.z_eff
    res = SpectralResult(timestamp_start=timestamp_start, timestamp_end=timestamp_end)

    # --- Convert to arrays and screen for NaN runs -------------------------
    arrs = [
        np.array(a, dtype=np.float64, copy=True)
        for a in [u_raw, v_raw, w_raw, T_sonic, co2, h2o]
    ]
    if any(a.ndim != 1 for a in arrs):
        raise ValueError("all six inputs must be one-dimensional")
    if len({a.size for a in arrs}) != 1:
        raise ValueError("all six inputs must have equal length")
    if arrs[0].size < 4:
        raise ValueError("at least 4 samples per channel are required")
    u_r, v_r, w_r, Ts, c, q = arrs

    # --- Vickers & Mahrt (1997) raw-data screening -------------------------
    # Diagnostic-only: records vm97_* flags but never discards the interval.
    # Runs on the raw signals before gap-filling, so it is recorded even for
    # intervals that short-circuit on the NaN test below.
    res.qc_flags.update(
        vickers_mahrt_screen(
            {"u": u_r, "v": v_r, "w": w_r, "T": Ts, "co2": c, "h2o": q},
            screening_config,
        )
    )

    channels = ("u", "v", "w", "T", "co2", "h2o")
    valid_channels = {}
    n_samples = u_r.size
    for key, arr in zip(channels, arrs, strict=True):
        finite = np.isfinite(arr)
        n_finite = int(np.count_nonzero(finite))
        fraction = n_finite / n_samples
        if n_finite == n_samples:
            status = "ok"
        else:
            missing = ~finite
            edges = np.diff(np.r_[False, missing, False].astype(np.int8))
            starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            status = "ok"
            if fraction < config.min_finite_fraction[key] or n_finite < 2:
                status = "insufficient_finite_data"
            elif np.any((ends - starts) / fs > config.max_gap_seconds):
                status = "gap_too_long"
            elif (missing[0] or missing[-1]) and config.endpoint_policy == "reject":
                status = "endpoint_gap"
            else:
                arr[missing] = np.interp(
                    np.flatnonzero(missing), np.flatnonzero(finite), arr[finite]
                )
                status = "interpolated"
        valid_channels[key] = status in ("ok", "interpolated")
        res.qc_flags[f"{key}_status"] = status
        res.qc_flags[f"{key}_finite_fraction"] = fraction
        if not valid_channels[key]:
            # Safe FFT placeholders; dependent products are masked below.
            arr.fill(0.0)

    if not all(valid_channels[key] for key in channels[:3]):
        res.qc_flags["interval_status"] = "invalid_wind"
        res.qc_flags["too_many_nans"] = any(
            res.qc_flags[f"{key}_status"] == "insufficient_finite_data"
            for key in channels[:3]
        )
        return res
    res.qc_flags["interval_status"] = (
        "ok" if all(valid_channels.values()) else "partial"
    )

    # --- Horizontal scalar wind speed & double rotation --------------------
    ws_horiz = np.hypot(u_r, v_r)
    res.ws_mean = float(ws_horiz.mean())
    res.ws_max = float(ws_horiz.max())

    u, v, w, wind_dir = rotate_wind(u_r, v_r, w_r)
    res.wind_dir = wind_dir

    # --- Batch detrend all 6 signals in one matrix operation ---------------
    # After gap-filling / zero-filling all 6 channels are finite; fall back to
    # the scalar _detrend_linear only if residual non-finite values remain.
    N = len(u)
    t_idx = np.arange(N, dtype=np.float64)
    t_mean = 0.5 * (N - 1)
    t_c = t_idx - t_mean
    t_var = float(np.dot(t_c, t_c))

    signals = np.empty((6, N), dtype=np.float64)
    signals[0] = u
    signals[1] = v
    signals[2] = w
    signals[3] = Ts
    signals[4] = c
    signals[5] = q

    all_finite = bool(np.isfinite(signals).all())
    if all_finite:
        sig_means = signals.mean(axis=1)
        res.u_mean = float(sig_means[0])
        res.T_mean = float(sig_means[3])

        slopes = (signals @ t_c) / t_var  # (6,) — one dot-product each
        intercepts = sig_means - slopes * t_mean
        detrended = signals
        detrended -= slopes[:, None] * t_idx + intercepts[:, None]

        # Single BLAS dgemv computes all 6 covariances with w_p at once, and
        # einsum computes all 6 channel variances without allocating a temporary.
        stds = np.sqrt(np.einsum("ij,ij->i", detrended, detrended) / N)
        res.sigma_u = float(stds[0])
        res.sigma_v = float(stds[1])
        res.sigma_w = float(stds[2])
        res.sigma_T = float(stds[3])
        res.sigma_co2 = float(stds[4])
        res.sigma_h2o = float(stds[5])

        w_p = detrended[2]
        covs = (detrended @ w_p) / N
        res.cov_wu = float(covs[0])
        cov_wv = float(covs[1])
        res.cov_wT = float(covs[3])
        res.cov_wCO2 = float(covs[4])
        res.cov_wH2O = float(covs[5])
    else:
        res.u_mean = float(np.nanmean(u))
        res.T_mean = float(np.nanmean(Ts))
        detrended = np.array([_detrend_linear(s) for s in signals])
        stds = np.sqrt(np.nanmean(detrended * detrended, axis=1))
        res.sigma_u = float(stds[0])
        res.sigma_v = float(stds[1])
        res.sigma_w = float(stds[2])
        res.sigma_T = float(stds[3])
        res.sigma_co2 = float(stds[4])
        res.sigma_h2o = float(stds[5])
        u_p, v_p, w_p, T_p, c_p, q_p = detrended
        res.cov_wT = float(np.nanmean(w_p * T_p))
        res.cov_wu = float(np.nanmean(w_p * u_p))
        cov_wv = float(np.nanmean(w_p * v_p))
        res.cov_wCO2 = float(np.nanmean(w_p * c_p))
        res.cov_wH2O = float(np.nanmean(w_p * q_p))

    # Optional scalar cross-covariance lag optimization (aligns both cov and cospectrum)
    lag_samples = int(round(config.max_lag_seconds * fs)) if config.max_lag_seconds > 0 else 0
    if lag_samples >= 1 and N > 2:
        max_k = min(lag_samples, N - 2)
        if valid_channels["co2"]:
            best_c = calc_max_covariance(w_p, detrended[4], lag=max_k)
            if best_c:
                k_c, cov_c = best_c[0]
                res.qc_flags["lag_samples_co2"] = int(k_c)
                if np.isfinite(cov_c):
                    detrended[4] = _shift_zero_padded(detrended[4], int(k_c))
                    res.cov_wCO2 = float(np.dot(detrended[4], w_p) / max(1, N - abs(int(k_c))))
        if valid_channels["h2o"]:
            best_q = calc_max_covariance(w_p, detrended[5], lag=max_k)
            if best_q:
                k_q, cov_q = best_q[0]
                res.qc_flags["lag_samples_h2o"] = int(k_q)
                if np.isfinite(cov_q):
                    detrended[5] = _shift_zero_padded(detrended[5], int(k_q))
                    res.cov_wH2O = float(np.dot(detrended[5], w_p) / max(1, N - abs(int(k_q))))

    T_K = res.T_mean + T_ZERO_C  # approximate potential temperature
    res.ustar = float((res.cov_wu**2 + cov_wv**2) ** 0.25)

    # --- Foken & Wichura (1996) 6-subwindow relative non-stationarity ------
    # Computed before Hamming windowing modifies `detrended` in-place.
    n_sub = 6
    sub_len = N // n_sub
    if all_finite and sub_len >= 2:
        sub = detrended[:, : n_sub * sub_len].reshape(6, n_sub, sub_len)
        sub_means = sub.mean(axis=2)
        ts_sub = np.arange(sub_len, dtype=np.float64) - 0.5 * (sub_len - 1)
        ts_sub_var = float(np.dot(ts_sub, ts_sub))
        sub_slopes = (sub @ ts_sub) / ts_sub_var if ts_sub_var > 0 else np.zeros((6, n_sub))
        sub_covs = (
            np.einsum("csj,sj->cs", sub, sub[2]) / sub_len
            - sub_means * sub_means[2]
            - sub_slopes * sub_slopes[2] * (ts_sub_var / sub_len)
        )
        sub_cov_means = sub_covs.mean(axis=1)
        for ch_idx, cov_val, rn_key, is_valid in (
            (0, res.cov_wu, "rn_uw", True),
            (3, res.cov_wT, "rn_wT", valid_channels["T"]),
            (4, res.cov_wCO2, "rn_wCO2", valid_channels["co2"]),
            (5, res.cov_wH2O, "rn_wH2O", valid_channels["h2o"]),
        ):
            if is_valid and np.isfinite(cov_val) and abs(cov_val) >= 1e-12:
                res.qc_flags[rn_key] = float(abs(1.0 - sub_cov_means[ch_idx] / cov_val))
            else:
                res.qc_flags[rn_key] = np.nan

    if abs(res.cov_wT) > 1e-10 and res.ustar > 0.01:
        res.L = -(res.ustar**3 * T_K) / (K_VON_KARMAN * G0 * res.cov_wT)
    else:
        res.L = np.nan

    res.zL = z / res.L if np.isfinite(res.L) and abs(res.L) > 0.1 else np.nan
    res.H = 1200.0 * res.cov_wT

    # --- Compute all 6 FFTs in one batched call ----------------------------
    # Window detrended in-place (the detrended time series are no longer needed).
    window = np.hamming(N)
    S2 = float(np.dot(window, window))
    norm = 1.0 / (fs * S2)

    detrended *= window
    # shape (6, N//2+1) — one rfft per signal, zero extra copies
    U_f, V_f, W_f, T_f, C_f, Q_f = np.fft.rfft(detrended, axis=1)

    freq_all = np.fft.rfftfreq(N, d=1.0 / fs)
    freq = freq_all[1:]  # positive frequencies, no DC

    def _csd(X, Y):
        """One-sided cospectral density from pre-computed FFTs (real-only)."""
        Sxy = (X.real * Y.real + X.imag * Y.imag) * norm
        _scale_one_sided(Sxy, N)
        return Sxy[1:]  # drop DC component

    # All cross-spectra from the same 6 FFT arrays — no redundant transforms
    cosp_wT_raw = _csd(W_f, T_f)
    cosp_wu_raw = _csd(W_f, U_f)
    cosp_wCO2_raw = _csd(W_f, C_f)
    cosp_wH2O_raw = _csd(W_f, Q_f)
    spec_u_raw = _csd(U_f, U_f)
    spec_v_raw = _csd(V_f, V_f)
    spec_w_raw = _csd(W_f, W_f)
    spec_T_raw = _csd(T_f, T_f)

    # --- Log-bin (compute frequency bin plan once, reuse across all 12) ----
    use_fast_bin = log_bin is _DEFAULT_LOG_BIN
    if use_fast_bin:
        plan = _prepare_log_bin(freq, bins_per_decade)

        def _bin(arr):
            return _apply_log_bin(plan, arr, all_finite=all_finite)
    else:

        def _bin(arr):
            return log_bin(freq, arr, bins_per_decade)

    freq_bin, cosp_wT = _bin(cosp_wT_raw)
    _, cosp_wu = _bin(cosp_wu_raw)
    _, cosp_wCO2 = _bin(cosp_wCO2_raw)
    _, cosp_wH2O = _bin(cosp_wH2O_raw)
    _, spec_u = _bin(spec_u_raw)
    _, spec_v = _bin(spec_v_raw)
    _, spec_w = _bin(spec_w_raw)
    _, spec_T = _bin(spec_T_raw)

    res.freq = freq_bin
    res.freq_nd = freq_bin * z / res.u_mean if res.u_mean > 0.5 else freq_bin * np.nan

    # n * Co(n)  — area-preserving form
    res.cosp_wT = freq_bin * cosp_wT
    res.cosp_wu = freq_bin * cosp_wu
    res.cosp_wCO2 = freq_bin * cosp_wCO2
    res.cosp_wH2O = freq_bin * cosp_wH2O
    res.spec_u = freq_bin * spec_u
    res.spec_v = freq_bin * spec_v
    res.spec_w = freq_bin * spec_w
    res.spec_T = freq_bin * spec_T

    # Normalised cospectra: n Co(n) / cov(w'x')
    def _safe_norm(arr, cov):
        return arr / cov if abs(cov) > 1e-12 else arr * np.nan

    res.ncosp_wT = _safe_norm(res.cosp_wT, res.cov_wT)
    res.ncosp_wu = _safe_norm(res.cosp_wu, res.cov_wu)
    res.ncosp_wCO2 = _safe_norm(res.cosp_wCO2, res.cov_wCO2)
    res.ncosp_wH2O = _safe_norm(res.cosp_wH2O, res.cov_wH2O)

    # --- Ogives (cumulative cospectrum, high → low) -------------------------
    # Reuse the raw cospectra and bin plan already computed above.
    d_freq = float(freq[1] - freq[0]) if len(freq) > 1 else 1.0

    def _ogive(cosp_raw):
        cum = np.cumsum(cosp_raw[::-1] * d_freq)[::-1]
        _, ogive_bin = _bin(cum)
        return ogive_bin

    res.ogive_wT = _ogive(cosp_wT_raw)
    res.ogive_wu = _ogive(cosp_wu_raw)
    res.ogive_wCO2 = _ogive(cosp_wCO2_raw)
    res.ogive_wH2O = _ogive(cosp_wH2O_raw)

    for key, suffix, covariance, sigma_attr in (
        ("T", "wT", "cov_wT", "sigma_T"),
        ("co2", "wCO2", "cov_wCO2", "sigma_co2"),
        ("h2o", "wH2O", "cov_wH2O", "sigma_h2o"),
    ):
        if not valid_channels[key]:
            setattr(res, covariance, np.nan)
            setattr(res, sigma_attr, np.nan)
            for prefix in ("cosp_", "ncosp_", "ogive_"):
                setattr(res, prefix + suffix, np.full_like(res.freq, np.nan))
    if not valid_channels["T"]:
        res.T_mean = res.H = res.L = res.zL = np.nan
        res.spec_T = np.full_like(res.freq, np.nan)
    return res


# ---------------------------------------------------------------------------
# Batch-process an entire file
# ---------------------------------------------------------------------------
_REQUIRED_COLUMNS = (
    "TIMESTAMP",
    "Ux",
    "Uy",
    "Uz",
    "T_SONIC",
    "CO2_density",
    "H2O_density",
)


def process_file(
    df,
    config: SiteConfig,
    bins_per_decade: int = 20,
    column_map: dict[str, str] | None = None,
    screening_config: ScreeningConfig | None = None,
) -> list[SpectralResult]:
    """
    Process all averaging intervals in a DataFrame.

    Accepts either a ``polars.DataFrame`` (preferred, returned by
    :func:`TaylorSwift.io.read_toa5`) or a legacy ``pandas.DataFrame``.
    The actual FFT pipeline operates entirely on NumPy arrays, so both
    input types produce identical results.

    Parameters
    ----------
    df : pl.DataFrame or pd.DataFrame
        Must contain (possibly via ``column_map``) the columns:
        ``TIMESTAMP``, ``Ux``, ``Uy``, ``Uz``, ``T_SONIC``,
        ``CO2_density``, ``H2O_density``.
    config : SiteConfig
        Station metadata.
    bins_per_decade : int
        Log-binning resolution.
    column_map : dict, optional
        Mapping of *your* column names to the canonical names above, the
        same convention as the pipelines' ``rename_map`` — e.g.
        ``{"u": "Ux", "v": "Uy", "w": "Uz", "Ts": "T_SONIC"}`` for a
        non-Campbell file.  Names absent from the frame are ignored.
    screening_config : ScreeningConfig, optional
        Thresholds for the Vickers & Mahrt raw-data screening, forwarded to
        :func:`process_interval`.  Pass ``ScreeningConfig(enabled=False)`` to
        skip screening.

    Returns
    -------
    list[SpectralResult]
        One result per averaging interval.
    """

    config.validate()
    _validate_bins(bins_per_decade)

    # Normalise to Polars (cheap no-op if already Polars)
    if not isinstance(df, pl.DataFrame):
        df = pl.from_pandas(df)

    if column_map:
        present = {src: dst for src, dst in column_map.items() if src in df.columns}
        if present:
            df = df.rename(present)

    missing = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"process_file: missing required column(s) {missing}. "
            f"Available columns: {list(df.columns)}. "
            f"Pass column_map={{'<your name>': '<canonical name>'}} to rename."
        )

    # Drop rows where the timestamp failed to parse, then sort. Both steps
    # copy the whole frame, so they are guarded: logger files normally have
    # no null timestamps and arrive already time-ordered.
    if df["TIMESTAMP"].null_count() > 0:
        df = df.filter(pl.col("TIMESTAMP").is_not_null())
    if len(df) == 0:
        return []
    if not df["TIMESTAMP"].is_sorted():
        df = df.sort("TIMESTAMP")

    # --- Build interval edge list without pandas ---------------------------
    period_sec = config.averaging_period * 60
    td = timedelta(seconds=period_sec)
    if td <= timedelta(0):
        raise ValueError("averaging_period must be at least one microsecond")

    t0_raw = df["TIMESTAMP"][0]  # Python datetime from Polars Datetime column
    t_end = df["TIMESTAMP"][-1]

    # Floor t0 to the nearest averaging-period boundary within its day
    day_secs = t0_raw.hour * 3600 + t0_raw.minute * 60 + t0_raw.second
    day_secs += t0_raw.microsecond / 1_000_000
    floored = (day_secs // period_sec) * period_sec
    t_start = t0_raw.replace(hour=0, minute=0, second=0, microsecond=0)
    t_start += timedelta(seconds=floored)

    edges = []
    t = t_start
    while t <= t_end:
        edges.append(t)
        t += td
    edges.append(t)  # sentinel past the last record

    # --- Warn if the declared sampling_freq looks wrong for this file ----------
    # Infer fs from the median inter-sample interval across the first 10 000
    # rows (cheap and avoids scanning the whole file).  If it deviates by
    # more than 20 % from config.sampling_freq the caller probably passed the
    # wrong SiteConfig — skip every interval silently would be the only
    # outcome, so a clear warning is more helpful than silence.
    if len(df) > 10:
        dt_us_series = (
            df[:10_000]["TIMESTAMP"].diff().dt.total_microseconds().drop_nulls()
        )
        dt_us_pos = dt_us_series.filter(dt_us_series > 0)
        if len(dt_us_pos) > 0:
            fs_data = 1_000_000.0 / float(dt_us_pos.median())
            if abs(fs_data - config.sampling_freq) / config.sampling_freq > 0.20:
                import warnings

                warnings.warn(
                    f"process_file: data appears to be sampled at {fs_data:.1f} Hz "
                    f"but config.sampling_freq = {config.sampling_freq} Hz.  "
                    f"Intervals requiring {int(config.averaging_period * 60 * config.sampling_freq):,} "
                    f"samples will be skipped.  Pass the correct sampling_freq to SiteConfig.",
                    stacklevel=2,
                )

    # --- Process each interval ---------------------------------------------
    n_expected = int(config.averaging_period * 60 * config.sampling_freq)
    results = []

    # Timestamps are sorted, so every interval is a contiguous row range:
    # locate all edges in one binary-search pass instead of re-filtering the
    # whole frame per interval (O(E log N) total instead of O(E·N)).
    ts = df["TIMESTAMP"].to_numpy()
    edges_np = np.array(edges, dtype="datetime64[us]").astype(ts.dtype)
    bounds = np.searchsorted(ts, edges_np, side="left")

    # Pre-extract column arrays once so each interval is a zero-copy NumPy slice
    # instead of slicing the Polars DataFrame and calling .to_numpy() 6x per window.
    u_all = df["Ux"].to_numpy()
    v_all = df["Uy"].to_numpy()
    w_all = df["Uz"].to_numpy()
    T_all = df["T_SONIC"].to_numpy()
    c_all = df["CO2_density"].to_numpy()
    q_all = df["H2O_density"].to_numpy()
    min_rows = max(4, 0.9 * n_expected)

    for i in range(len(edges) - 1):
        s_idx = int(bounds[i])
        e_idx = int(bounds[i + 1])

        if (e_idx - s_idx) < min_rows:
            continue  # skip intervals with > 10 % missing records

        res = process_interval(
            u_raw=u_all[s_idx:e_idx],
            v_raw=v_all[s_idx:e_idx],
            w_raw=w_all[s_idx:e_idx],
            T_sonic=T_all[s_idx:e_idx],
            co2=c_all[s_idx:e_idx],
            h2o=q_all[s_idx:e_idx],
            config=config,
            timestamp_start=edges[i],
            timestamp_end=edges[i + 1],
            bins_per_decade=bins_per_decade,
            screening_config=screening_config,
        )
        results.append(res)

    return results
