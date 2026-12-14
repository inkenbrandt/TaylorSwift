"""
End-to-end validation tests mirroring ``validate_cospectra.py`` and
``validate_process_file.py``.

Covers:
  * Core spectral properties (positivity, symmetry, self-cospectrum == PSD,
    logarithmic binning monotonicity, exact windowed Parseval identity).
  * Double wind-coordinate rotation invariants (zero mean v/w, direction range,
    speed conservation).
  * End-to-end ``read_toa5`` -> ``process_file`` validation against the real
    example TOA5 file(s) in ``examples/data/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from TaylorSwift.config import SiteConfig
from TaylorSwift.core import process_file, process_interval
from TaylorSwift.cospectra import compute_cospectrum, compute_spectrum, log_bin
from TaylorSwift.io import read_toa5
from TaylorSwift.results import SpectralResult
from TaylorSwift.rotations import rotate_wind

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_DATA_DIR = REPO_ROOT / "examples" / "data"
EXAMPLE_DAT_FILES = (
    sorted(EXAMPLE_DATA_DIR.glob("*.dat")) if EXAMPLE_DATA_DIR.exists() else []
)

_REQUIRED_COLUMNS = (
    "TIMESTAMP",
    "Ux",
    "Uy",
    "Uz",
    "T_SONIC",
    "CO2_density",
    "H2O_density",
)

_DEFAULT_SITE_CONFIG = SiteConfig(
    z_measurement=3.5,
    z_canopy=0.4,
    sampling_freq=20.0,
    averaging_period=30.0,
)


def _detect_sampling_freq(df, fallback: float) -> float:
    """Infer sampling frequency [Hz] from the median positive timestamp step."""
    if "TIMESTAMP" not in df.columns or len(df) <= 100:
        return fallback
    dt_ms = df["TIMESTAMP"].diff().dt.total_milliseconds().drop_nulls()
    dt_ms_pos = dt_ms.filter(dt_ms > 0)
    if len(dt_ms_pos) == 0:
        return fallback
    median_dt_ms = float(dt_ms_pos.median())
    if median_dt_ms <= 0:
        return fallback
    fs_detected = round(1000.0 / median_dt_ms, 1)
    return fs_detected if abs(fs_detected - fallback) > 1.0 else fallback


# ---------------------------------------------------------------------------
# Functional equivalent of validate_cospectra.py
# ---------------------------------------------------------------------------
class TestValidateCospectra:
    """Validation checks from ``validate_cospectra.py``."""

    @staticmethod
    def _synthetic_pair(n: int = 4096, seed: int = 42):
        rng = np.random.default_rng(seed)
        return rng.normal(0.0, 1.0, n), rng.normal(0.0, 1.0, n)

    def test_compute_cospectrum_basic(self):
        x, y = self._synthetic_pair()
        freq, cospec = compute_cospectrum(x, y, fs=20.0)
        assert len(freq) == len(cospec)
        assert np.all(freq > 0)
        assert np.all(np.isfinite(cospec))

    def test_compute_spectrum_non_negative(self):
        x, _ = self._synthetic_pair()
        freq_sp, psd = compute_spectrum(x, fs=20.0)
        assert len(freq_sp) == len(psd)
        assert np.all(psd >= 0)

    def test_self_cospectrum_equals_spectrum(self):
        x, _ = self._synthetic_pair()
        freq_sp, psd = compute_spectrum(x, fs=20.0)
        freq_self, cospec_self = compute_cospectrum(x, x, fs=20.0)
        np.testing.assert_allclose(freq_self, freq_sp, rtol=1e-10)
        np.testing.assert_allclose(cospec_self, psd, rtol=1e-10)

    def test_cross_spectrum_symmetry(self):
        x, y = self._synthetic_pair()
        freq_xy, cospec_xy = compute_cospectrum(x, y, fs=20.0)
        freq_yx, cospec_yx = compute_cospectrum(y, x, fs=20.0)
        np.testing.assert_allclose(freq_xy, freq_yx, rtol=1e-10)
        np.testing.assert_allclose(cospec_xy, cospec_yx, rtol=1e-10)

    def test_log_bin_monotonic_and_reduced(self):
        x, _ = self._synthetic_pair()
        freq_sp, psd = compute_spectrum(x, fs=20.0)
        freq_bin, spec_bin = log_bin(freq_sp, psd, bins_per_decade=20)
        assert len(freq_bin) > 0
        assert len(freq_bin) == len(spec_bin)
        assert len(freq_bin) <= len(freq_sp)
        assert np.all(np.diff(freq_bin) > 0)

    def test_windowed_parseval_identity(self):
        x, _ = self._synthetic_pair()
        freq_sp, psd = compute_spectrum(x, fs=20.0)
        df = freq_sp[1] - freq_sp[0]
        integral = np.sum(psd) * df
        h = np.hamming(len(x))
        variance = (np.sum((h * x) ** 2) - np.sum(h * x) ** 2 / len(x)) / np.sum(h**2)
        np.testing.assert_allclose(integral, variance, rtol=1e-12, atol=1e-14)

    def test_wind_rotation_invariants(self):
        rng = np.random.default_rng(43)
        n = 1000
        u = 5.0 + rng.normal(0.0, 0.5, n)
        v = 2.0 + rng.normal(0.0, 0.5, n)
        w = 0.2 + rng.normal(0.0, 0.3, n)

        u_rot, v_rot, w_rot, wind_dir = rotate_wind(u, v, w)

        assert abs(np.nanmean(v_rot)) < 1e-10
        assert abs(np.nanmean(w_rot)) < 1e-10
        assert 0.0 <= wind_dir < 360.0

        speed_before = np.sqrt(np.mean(u) ** 2 + np.mean(v) ** 2 + np.mean(w) ** 2)
        speed_after = np.sqrt(
            np.mean(u_rot) ** 2 + np.mean(v_rot) ** 2 + np.mean(w_rot) ** 2
        )
        assert abs(speed_after / speed_before - 1.0) < 0.01

    @pytest.mark.skipif(not EXAMPLE_DAT_FILES, reason="No example TOA5 .dat files found")
    @pytest.mark.parametrize("dat_file", EXAMPLE_DAT_FILES, ids=lambda p: p.name)
    def test_read_real_toa5_and_process_interval(self, dat_file: Path):
        df, _meta = read_toa5(dat_file, parse_dates=True, drop_diagnostics=True)
        assert len(df) > 0
        for col in _REQUIRED_COLUMNS:
            assert col in df.columns

        fs = _detect_sampling_freq(df, _DEFAULT_SITE_CONFIG.sampling_freq)
        cfg = SiteConfig(
            z_measurement=_DEFAULT_SITE_CONFIG.z_measurement,
            z_canopy=_DEFAULT_SITE_CONFIG.z_canopy,
            sampling_freq=fs,
            averaging_period=_DEFAULT_SITE_CONFIG.averaging_period,
        )
        sub = df[: min(len(df), 2048)]
        res = process_interval(
            u_raw=sub["Ux"].to_numpy(),
            v_raw=sub["Uy"].to_numpy(),
            w_raw=sub["Uz"].to_numpy(),
            T_sonic=sub["T_SONIC"].to_numpy(),
            co2=sub["CO2_density"].to_numpy(),
            h2o=sub["H2O_density"].to_numpy(),
            config=cfg,
        )
        assert isinstance(res, SpectralResult)
        assert len(res.freq) > 0


# ---------------------------------------------------------------------------
# Functional equivalent of validate_process_file.py
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def processed_example_files() -> list[tuple[Path, list[SpectralResult]]]:
    """Read and process each example TOA5 file once per test module."""
    if not EXAMPLE_DAT_FILES:
        pytest.skip("No example TOA5 .dat files found in examples/data/")

    outputs: list[tuple[Path, list[SpectralResult]]] = []
    for fp in EXAMPLE_DAT_FILES:
        df, _meta = read_toa5(fp, parse_dates=True)
        for col in _REQUIRED_COLUMNS:
            assert col in df.columns, f"{fp.name}: missing required column {col}"
        assert df["TIMESTAMP"].null_count() == 0

        fs = _detect_sampling_freq(df, _DEFAULT_SITE_CONFIG.sampling_freq)
        file_config = SiteConfig(
            z_measurement=_DEFAULT_SITE_CONFIG.z_measurement,
            z_canopy=_DEFAULT_SITE_CONFIG.z_canopy,
            sampling_freq=fs,
            averaging_period=_DEFAULT_SITE_CONFIG.averaging_period,
        )
        results = process_file(df, file_config)
        outputs.append((fp, results))
    return outputs


class TestValidateProcessFile:
    """End-to-end validation checks from ``validate_process_file.py``."""

    def test_example_files_produce_intervals(self, processed_example_files):
        for fp, results in processed_example_files:
            assert len(results) > 0, f"{fp.name}: expected at least one interval"

    def test_frequency_arrays_valid(self, processed_example_files):
        for _fp, results in processed_example_files:
            for res in results:
                assert len(res.freq) > 0
                assert np.all(res.freq > 0)
                assert np.all(np.diff(res.freq) > 0)

    def test_cospectra_shapes_and_finiteness(self, processed_example_files):
        for _fp, results in processed_example_files:
            for res in results:
                n = len(res.freq)
                for attr in ("cosp_wT", "cosp_wu", "cosp_wCO2", "cosp_wH2O"):
                    arr = getattr(res, attr)
                    assert len(arr) == n
                    assert np.all(np.isfinite(arr))

    def test_power_spectra_non_negative(self, processed_example_files):
        for _fp, results in processed_example_files:
            for res in results:
                n = len(res.freq)
                for attr in ("spec_u", "spec_v", "spec_w", "spec_T"):
                    arr = getattr(res, attr)
                    assert len(arr) == n
                    assert np.all(arr >= -1e-12)

    def test_ogive_shapes(self, processed_example_files):
        for _fp, results in processed_example_files:
            for res in results:
                n = len(res.freq)
                for attr in ("ogive_wT", "ogive_wu", "ogive_wCO2", "ogive_wH2O"):
                    assert len(getattr(res, attr)) == n

    def test_turbulence_statistics_plausible(self, processed_example_files):
        for _fp, results in processed_example_files:
            for res in results:
                assert np.isfinite(res.u_mean) and res.u_mean > 0
                assert np.isfinite(res.ustar) and res.ustar >= 0
                assert np.isfinite(res.T_mean)
                assert not res.qc_flags.get("too_many_nans", False)

    def test_cospectrum_wT_parseval_consistency(self, processed_example_files):
        for _fp, results in processed_example_files:
            for res in results:
                n = len(res.freq)
                zL_ok = np.isfinite(res.zL) and abs(res.zL) <= 1.5
                if abs(res.cov_wT) > 0.005 and n > 1 and zL_ok:
                    d_ln_f = np.diff(np.log(res.freq)).mean()
                    integral = np.sum(res.cosp_wT) * d_ln_f
                    ratio = integral / res.cov_wT
                    assert 0.05 < ratio < 20.0
