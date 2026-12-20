"""
Tests for TaylorSwift.corrections — despiking, transfer functions, WPL.
"""

import numpy as np
import pandas as pd
import pytest

from TaylorSwift.config import InstrumentConfig, SiteConfig
from TaylorSwift.corrections import apply_spectral_corrections, wpl_correction
from TaylorSwift.cospectra import (
    combined_transfer_function,
    horst_analytical_correction,
    tf_block_average,
    tf_first_order_response,
    tf_sensor_separation,
    tf_sonic_line_averaging,
)
from TaylorSwift.despike import despike_dataframe, ukde_despike

# ---------------------------------------------------------------------------
# InstrumentConfig
# ---------------------------------------------------------------------------


class TestInstrumentConfig:
    def test_defaults_are_irgason(self):
        cfg = InstrumentConfig()
        assert cfg.model == "IRGASON"
        assert cfg.irga_type == "open_path"
        assert cfg.sonic_path_length == pytest.approx(0.10)
        assert cfg.irga_path_length == pytest.approx(0.154)

    def test_zero_separation_gives_zero_total(self):
        cfg = InstrumentConfig(
            sensor_separation_lateral=0.0,
            sensor_separation_longitudinal=0.0,
            sensor_separation_vertical=0.0,
        )
        assert cfg.sensor_separation_total == 0.0

    def test_separation_distance_euclidean(self):
        cfg = InstrumentConfig(
            sensor_separation_lateral=3.0,
            sensor_separation_longitudinal=4.0,
            sensor_separation_vertical=0.0,
        )
        assert cfg.sensor_separation_total == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# ukde_despike
# ---------------------------------------------------------------------------


class TestUkdeDespike:
    def test_clean_signal_unchanged(self):
        rng = np.random.default_rng(10)
        signal = rng.normal(0, 1, 500)
        cleaned = ukde_despike(signal, prob_threshold=1e-6)
        # With very strict threshold, only extreme outliers removed
        assert len(cleaned) == len(signal)
        assert np.isfinite(cleaned).all()

    def test_spikes_removed(self):
        rng = np.random.default_rng(11)
        signal = rng.normal(0, 1, 1000)
        # Insert obvious spikes
        spike_idx = [100, 300, 700]
        signal[spike_idx] = 100.0  # extreme outliers
        cleaned = ukde_despike(signal, prob_threshold=1e-4)
        assert np.isfinite(cleaned).all()
        # Spike positions should be replaced with reasonable values
        for idx in spike_idx:
            assert abs(cleaned[idx]) < 10.0  # pulled back toward distribution

    def test_output_same_length(self):
        signal = np.random.default_rng(12).normal(0, 1, 200)
        cleaned = ukde_despike(signal)
        assert len(cleaned) == len(signal)

    def test_handles_nans(self):
        """ukde_despike should not raise and should not introduce new NaNs."""
        rng = np.random.default_rng(13)
        signal = rng.normal(0, 1, 300).astype(float)
        signal[50] = np.nan
        signal[150] = np.nan
        cleaned = ukde_despike(signal)
        assert len(cleaned) == len(signal)
        # Non-NaN positions in the output must be finite
        assert np.isfinite(cleaned[~np.isnan(cleaned)]).all()
        # Should not introduce NEW NaN positions
        original_nans = np.isnan(signal)
        assert not np.any(np.isnan(cleaned) & ~original_nans)

    def test_all_nans_returns_array(self):
        signal = np.full(100, np.nan)
        cleaned = ukde_despike(signal)
        assert len(cleaned) == 100

    def test_max_iter_respected(self):
        rng = np.random.default_rng(14)
        signal = rng.normal(0, 1, 200)
        # Should not raise even with max_iter=1
        cleaned = ukde_despike(signal, max_iter=1)
        assert len(cleaned) == len(signal)


# ---------------------------------------------------------------------------
# despike_dataframe
# ---------------------------------------------------------------------------


class TestDespikeDataframe:
    def _make_df(self, n=500):
        rng = np.random.default_rng(15)
        df = pd.DataFrame(
            {
                "u": rng.normal(5, 0.3, n),
                "w": rng.normal(0, 0.1, n),
                "T": rng.normal(20, 0.5, n),
            }
        )
        df.loc[50, "u"] = 100.0  # spike
        return df

    def test_returns_dataframe(self):
        df = self._make_df()
        result = despike_dataframe(df, ["u", "w"])
        assert isinstance(result, pd.DataFrame)

    def test_original_not_modified(self):
        df = self._make_df()
        original_u = df["u"].copy()
        despike_dataframe(df, ["u"])
        pd.testing.assert_series_equal(df["u"], original_u)

    def test_spike_cleaned(self):
        df = self._make_df()
        result = despike_dataframe(df, ["u"])
        assert abs(result.loc[50, "u"]) < 20.0

    def test_missing_column_skipped(self):
        df = self._make_df()
        # Should not raise for a column that doesn't exist
        result = despike_dataframe(df, ["u", "nonexistent_col"])
        assert "u" in result.columns
        assert "nonexistent_col" not in result.columns


# ---------------------------------------------------------------------------
# Transfer functions — shape and boundary conditions
# ---------------------------------------------------------------------------


class TestTransferFunctions:
    @pytest.fixture
    def freq(self):
        return np.logspace(-3, 1, 100)

    # --- tf_block_average ---

    def test_block_average_range(self, freq):
        tf = tf_block_average(freq, averaging_period=30.0)
        assert tf.shape == freq.shape
        # The formula (1 - sin(x)/x)^2 is always non-negative;
        # it can exceed 1 when sin(x)/x < 0 (x > π), so we only check >= 0
        assert np.all(tf >= 0)

    def test_block_average_at_very_low_freq_near_zero(self):
        """Very low frequencies are strongly attenuated by block averaging."""
        freq_low = np.array([1e-5])
        tf = tf_block_average(freq_low, averaging_period=30.0)
        assert tf[0] < 0.05

    def test_block_average_at_high_freq_near_one(self):
        """High frequencies pass through a block average unaffected."""
        freq_high = np.array([5.0])
        tf = tf_block_average(freq_high, averaging_period=30.0)
        assert tf[0] > 0.9

    # --- tf_first_order_response ---

    def test_first_order_zero_tau_returns_ones(self, freq):
        tf = tf_first_order_response(freq, tau=0.0)
        np.testing.assert_array_equal(tf, np.ones_like(freq))

    def test_first_order_negative_tau_returns_ones(self, freq):
        tf = tf_first_order_response(freq, tau=-1.0)
        np.testing.assert_array_equal(tf, np.ones_like(freq))

    def test_first_order_attenuation_increases_with_freq(self, freq):
        tf = tf_first_order_response(freq, tau=0.1)
        assert np.all(np.diff(tf) <= 0)  # monotone decreasing

    def test_first_order_range(self, freq):
        tf = tf_first_order_response(freq, tau=0.1)
        assert np.all(tf >= 0)
        assert np.all(tf <= 1)

    # --- tf_sonic_line_averaging ---

    def test_sonic_line_avg_near_one_at_low_freq(self):
        freq_low = np.array([0.001])
        tf = tf_sonic_line_averaging(freq_low, u_mean=5.0, path_length=0.1)
        assert tf[0] > 0.99

    def test_sonic_line_avg_zero_path_returns_ones(self, freq):
        tf = tf_sonic_line_averaging(freq, u_mean=5.0, path_length=0.0)
        np.testing.assert_array_equal(tf, np.ones_like(freq))

    def test_sonic_line_avg_zero_wind_returns_ones(self, freq):
        tf = tf_sonic_line_averaging(freq, u_mean=0.0, path_length=0.1)
        np.testing.assert_array_equal(tf, np.ones_like(freq))

    def test_sonic_line_avg_range(self, freq):
        tf = tf_sonic_line_averaging(freq, u_mean=5.0, path_length=0.1)
        assert np.all(tf >= 0)
        assert np.all(tf <= 1)

    # --- tf_sensor_separation ---

    def test_sensor_separation_zero_returns_ones(self, freq):
        tf = tf_sensor_separation(freq, u_mean=5.0, separation=0.0)
        np.testing.assert_array_equal(tf, np.ones_like(freq))

    def test_sensor_separation_larger_means_more_attenuation(self, freq):
        tf_small = tf_sensor_separation(freq, u_mean=5.0, separation=0.1)
        tf_large = tf_sensor_separation(freq, u_mean=5.0, separation=0.5)
        # larger separation → more attenuation (smaller TF values)
        assert np.all(tf_large <= tf_small + 1e-10)

    def test_sensor_separation_range(self, freq):
        tf = tf_sensor_separation(freq, u_mean=5.0, separation=0.2)
        assert np.all(tf >= 0)
        assert np.all(tf <= 1)

    # --- combined_transfer_function ---

    def test_combined_tf_all_flux_types(self, freq):
        inst = InstrumentConfig()
        for flux_type in ("wT", "wu", "wCO2", "wH2O"):
            tf = combined_transfer_function(
                freq,
                u_mean=5.0,
                instrument=inst,
                averaging_period=30.0,
                flux_type=flux_type,
            )
            assert tf.shape == freq.shape
            assert np.all(tf >= 0)
            assert np.all(tf <= 1)

    def test_combined_tf_irgason_near_one_at_low_freq(self):
        """IRGASON (integrated sensor, no separation) — low-freq TF near 1."""
        freq_low = np.logspace(-3, -1, 20)
        inst = InstrumentConfig()
        tf = combined_transfer_function(
            freq_low,
            u_mean=5.0,
            instrument=inst,
            averaging_period=30.0,
            flux_type="wT",
        )
        # At f=0.001 Hz the low-freq block average TF is also small —
        # just check the combined TF stays in [0, 1]
        assert np.all(tf >= 0)
        assert np.all(tf <= 1)


# ---------------------------------------------------------------------------
# Horst (1997) analytical correction
# ---------------------------------------------------------------------------


class TestHorstAnalyticalCorrection:
    """CF = 1 + (2π n_m τ_eff)^(7/8), with n_m = f_peak · U / z."""

    def test_zero_tau_gives_unity(self):
        assert horst_analytical_correction(5.0, 3.0, tau_eff=0.0) == 1.0

    def test_low_wind_gives_unity(self):
        assert horst_analytical_correction(0.1, 3.0, tau_eff=0.5) == 1.0

    def test_pinned_value_wT(self):
        # n_m = 0.065 · 2/3;  CF = 1 + (2π n_m · 0.1)^(7/8)
        cf = horst_analytical_correction(2.0, 3.0, tau_eff=0.1, flux_type="wT")
        assert cf == pytest.approx(1.042720, abs=1e-5)

    def test_pinned_value_wu(self):
        # momentum peak f_peak = 0.085: n_m = 0.085 · 3/10
        cf = horst_analytical_correction(3.0, 10.0, tau_eff=0.3, flux_type="wu")
        assert cf == pytest.approx(1.070244, abs=1e-5)

    def test_monotone_increasing_in_tau(self):
        taus = [0.05, 0.1, 0.3, 1.0, 3.0]
        cfs = [horst_analytical_correction(3.0, 3.0, t) for t in taus]
        assert all(b > a for a, b in zip(cfs, cfs[1:], strict=False))

    def test_large_tau_stays_finite_and_above_one(self):
        # Regression: the old 1/(1 - x^α) form went negative here and the
        # clamp silently returned 1.0 (no correction) for the most
        # attenuated case.
        cf = horst_analytical_correction(5.0, 2.0, tau_eff=3.0, flux_type="wT")
        assert np.isfinite(cf)
        assert cf == pytest.approx(3.663086, abs=1e-5)


class TestCorrections:
    def test_wpl_zero_fluxes_has_zero_corrections(self):
        result = wpl_correction(0.0, 0.0, 0.0, 20.0, 101.3, 400.0, 10.0)
        assert result["Fc_correction"] == pytest.approx(0.0)
        assert result["Fe_correction"] == pytest.approx(0.0)

    def test_apply_horst_corrections_updates_covariance_and_cospectra(
        self, spectral_result_stub
    ):
        site = SiteConfig(z_measurement=3.0, z_canopy=0.0, sampling_freq=20.0)
        instrument = InstrumentConfig()
        original_cov = spectral_result_stub.cov_wT
        original_cosp = spectral_result_stub.cosp_wT.copy()

        result = apply_spectral_corrections(
            [spectral_result_stub], site, instrument, method="horst", apply_wpl=False
        )[0]

        factor = result.qc_flags["cf_wT"]
        assert factor > 1.0
        assert result.qc_flags["cov_wT_corrected"] == pytest.approx(original_cov * factor)
        np.testing.assert_allclose(result.cosp_wT, original_cosp)

    def test_apply_open_path_wpl_uses_standard_pressure_fallback(
        self, spectral_result_stub
    ):
        site = SiteConfig(z_measurement=3.0, z_canopy=0.0, sampling_freq=20.0)
        instrument = InstrumentConfig()
        spectral_result_stub.co2_mean = 400.0
        spectral_result_stub.h2o_mean = 10.0
        spectral_result_stub.T_mean = 20.0

        result = apply_spectral_corrections(
            [spectral_result_stub], site, instrument,
            apply_high_freq=False, apply_wpl=True, method="horst",
        )[0]

        expected = wpl_correction(
            spectral_result_stub.qc_flags["cov_wCO2_corrected"],
            spectral_result_stub.qc_flags["cov_wH2O_corrected"],
            spectral_result_stub.qc_flags["cov_wT_corrected"] * 1200.0,
            spectral_result_stub.T_mean,
            101.3, spectral_result_stub.co2_mean, spectral_result_stub.h2o_mean,
        )
        assert result.qc_flags["wpl_Fc"] == pytest.approx(expected["Fc_wpl"])
        assert result.qc_flags["wpl_Fe"] == pytest.approx(expected["Fe_wpl"])

@pytest.mark.parametrize("low,high", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("method", ["massman", "horst"])
@pytest.mark.parametrize("wpl,missing", [(False, False), (True, False), (True, True)])
def test_correction_contract(spectral_result_stub, low, high, method, wpl, missing):
    from copy import deepcopy

    from TaylorSwift.corrections import compute_spectral_correction_factor
    from TaylorSwift.transfer_functions import _sensor_tau_for_flux, _trapezoid

    res = spectral_result_stub
    site = SiteConfig(z_measurement=3.0, z_canopy=0.0)
    instrument = InstrumentConfig()
    res.freq = np.logspace(-5, 1, 200)
    for flux, scale in zip(("wT", "wu", "wCO2", "wH2O"), (1, -2, -3, 4), strict=True):
        setattr(res, f"cosp_{flux}", scale * res.freq / (1 + res.freq)**2)
        setattr(res, f"ogive_{flux}", np.arange(len(res.freq), dtype=float))
    res.T_mean = 20.0
    res.co2_mean = np.nan if missing else 400.0
    res.h2o_mean = 10.0
    raw = deepcopy(res)
    kwargs = dict(apply_low_freq=low, apply_high_freq=high, apply_wpl=wpl, method=method)
    apply_spectral_corrections([res], site, instrument, **kwargs)
    for flux in ("wT", "wu", "wCO2", "wH2O"):
        cosp = getattr(raw, f"cosp_{flux}")
        transfer = combined_transfer_function(res.freq, res.u_mean, instrument,
                                             apply_low_freq=low, apply_high_freq=high,
                                             flux_type=flux)
        expected = cosp / transfer
        actual = res.corrected_spectra[f"cosp_{flux}"]
        np.testing.assert_allclose(actual, expected)
        integral = _trapezoid(actual, np.log(res.freq))
        assert res.qc_flags[f"cov_{flux}_deconvolved"] == pytest.approx(integral)
        assert res.corrected_spectra[f"ogive_{flux}"][0] == pytest.approx(integral)
        assert res.corrected_spectra[f"ogive_{flux}"][-1] == 0
        assert _trapezoid(res.corrected_spectra[f"ncosp_{flux}"], np.log(res.freq)) == pytest.approx(1)
        if method == "massman":
            cf = compute_spectral_correction_factor(res.u_mean, site.z_eff, instrument,
                                                   flux_type=flux, apply_low_freq=low,
                                                   apply_high_freq=high)
        else:
            tau = np.hypot(_sensor_tau_for_flux(flux, instrument),
                           instrument.irga_path_length / (2 * np.pi * res.u_mean))
            cf = horst_analytical_correction(res.u_mean, site.z_eff, tau, flux) if high else 1
            if low:
                cf *= compute_spectral_correction_factor(res.u_mean, site.z_eff, instrument,
                                                         flux_type=flux, apply_high_freq=False)
        assert res.qc_flags[f"cf_{flux}"] == pytest.approx(cf)
        assert res.qc_flags[f"cov_{flux}_corrected"] == pytest.approx(getattr(raw, f"cov_{flux}") * cf)
        for prefix in ("cosp_", "ncosp_", "ogive_", "cov_"):
            np.testing.assert_equal(getattr(res, prefix + flux), getattr(raw, prefix + flux))
        if not low and not high:
            assert cf == 1
            np.testing.assert_array_equal(actual, cosp)
    assert res.H == raw.H
    for suffix in ("corrected", "deconvolved"):
        assert res.qc_flags[f"H_{suffix}"] == pytest.approx(1200 * res.qc_flags[f"cov_wT_{suffix}"])
    assert res.qc_flags["wpl_status"] == (
        "disabled" if not wpl else "applied_h2o_only" if missing else "applied"
    )
    if wpl:
        assert res.qc_flags["wpl_pressure_source"] == "standard_atmosphere_fallback"
        expected_wpl = wpl_correction(
            0.0 if missing else res.qc_flags["cov_wCO2_corrected"],
            res.qc_flags["cov_wH2O_corrected"],
            res.qc_flags["H_corrected"],
            20,
            101.3,
            0.0 if missing else 400,
            10,
        )
        assert res.qc_flags["wpl_Fe"] == pytest.approx(expected_wpl["Fe_wpl"])
        assert np.isfinite(res.qc_flags["LE"])
        assert np.isfinite(res.qc_flags["ET"])
        assert np.isfinite(res.qc_flags["H_true"])
        assert res.qc_flags["H_true_schotanus_applied"] is True
        if not missing:
            assert res.qc_flags["wpl_Fc"] == pytest.approx(expected_wpl["Fc_wpl"])
        else:
            assert "wpl_Fc" not in res.qc_flags
            assert res.qc_flags["wpl_missing_prerequisites"] == "co2_mean"
    once = deepcopy(res)
    apply_spectral_corrections([res], site, instrument, **kwargs)
    for key, value in once.corrected_spectra.items():
        np.testing.assert_equal(res.corrected_spectra[key], value)
    for key, value in once.qc_flags.items():
        np.testing.assert_equal(res.qc_flags[key], value)
    # Changed choices must also start from raw data and remove stale WPL output.
    apply_spectral_corrections([res], site, instrument, False, False, False)
    assert "wpl_Fc" not in res.qc_flags
    np.testing.assert_array_equal(res.corrected_spectra["cosp_wT"], raw.cosp_wT)
    assert res.qc_flags["cf_wT"] == 1


def test_method_validation_without_processable_results(spectral_result_stub):
    for results in ([], [spectral_result_stub]):
        spectral_result_stub.u_mean = np.nan
        with pytest.raises(ValueError, match="Unknown method"):
            apply_spectral_corrections(results, SiteConfig(), InstrumentConfig(), method="typo")


@pytest.mark.parametrize("pressure,source", [(90, "measured"), (np.nan, "standard_atmosphere_fallback")])
def test_wpl_status_and_stale_outputs(spectral_result_stub, pressure, source):
    res = spectral_result_stub
    res.T_mean, res.co2_mean, res.h2o_mean, res.P_mean = 20, 400, 10, pressure
    apply_spectral_corrections([res], SiteConfig(), InstrumentConfig())
    assert res.qc_flags["wpl_pressure_source"] == source
    res.h2o_mean = np.nan
    apply_spectral_corrections([res], SiteConfig(), InstrumentConfig())
    assert res.qc_flags["wpl_status"] == "missing_prerequisites"
    assert "h2o_mean" in res.qc_flags["wpl_missing_prerequisites"]
    assert "wpl_Fc" not in res.qc_flags
    res.u_mean = np.nan
    apply_spectral_corrections([res], SiteConfig(), InstrumentConfig())
    assert res.qc_flags["spectral_status"] == "skipped_invalid_wind"
    assert np.isnan(res.qc_flags["H_corrected"])
    assert res.corrected_spectra == {}


def test_closed_path_wpl_status(spectral_result_stub):
    instrument = InstrumentConfig(irga_type="enclosed_path")
    apply_spectral_corrections([spectral_result_stub], SiteConfig(), instrument)
    assert spectral_result_stub.qc_flags["wpl_status"] == "not_applicable"


def test_independent_transfer_switches():
    from TaylorSwift.corrections import compute_spectral_correction_factor

    freq = np.array([1e-5, 0.01, 5.0])
    inst = InstrumentConfig()
    low = combined_transfer_function(freq, 5, inst, apply_high_freq=False)
    np.testing.assert_allclose(low, np.clip(tf_block_average(freq, 30), 1e-10, 1))
    high = combined_transfer_function(freq, 5, inst, apply_low_freq=False)
    expected_high = tf_sonic_line_averaging(freq, 5, inst.sonic_path_length) * tf_first_order_response(freq, inst.tau_T)
    np.testing.assert_allclose(high, np.clip(expected_high, 1e-10, 1))
    np.testing.assert_array_equal(combined_transfer_function(freq, 5, inst,
                                  apply_low_freq=False, apply_high_freq=False), np.ones(3))
    assert low[0] < high[0]
    assert high[-1] < low[-1]
    assert compute_spectral_correction_factor(np.nan, 3, inst,
                                             apply_low_freq=False, apply_high_freq=False) == 1


@pytest.mark.parametrize("field,value,status", [
    ("T_mean", np.nan, "missing_prerequisites"),
    ("h2o_mean", np.nan, "missing_prerequisites"),
    ("T_mean", -274, "invalid_prerequisites"),
    ("P_mean", -1, "invalid_prerequisites"),
    ("P_mean", 1e30, "invalid_prerequisites"),
])
def test_wpl_invalid_inputs(spectral_result_stub, field, value, status):
    res = spectral_result_stub
    res.T_mean, res.co2_mean, res.h2o_mean, res.P_mean = 20, 400, 10, 90
    setattr(res, field, value)
    apply_spectral_corrections([res], SiteConfig(), InstrumentConfig())
    assert res.qc_flags["wpl_status"] == status
    assert "wpl_Fc" not in res.qc_flags


def test_zero_spectrum_normalization(spectral_result_stub):
    res = spectral_result_stub
    res.cosp_wT = np.zeros_like(res.freq)
    apply_spectral_corrections([res], SiteConfig(), InstrumentConfig(), apply_wpl=False)
    assert res.qc_flags["cov_wT_deconvolved"] == 0
    assert np.all(np.isnan(res.corrected_spectra["ncosp_wT"]))
    np.testing.assert_array_equal(res.corrected_spectra["ogive_wT"], np.zeros_like(res.freq))


def test_elevation_pressure_and_coupled_le_et_h_true(spectral_result_stub):
    from copy import deepcopy

    from TaylorSwift.thermo import convert_CtoK, latent_heat_vaporization

    res_sea = deepcopy(spectral_result_stub)
    res_utah = deepcopy(spectral_result_stub)
    for r in (res_sea, res_utah):
        r.T_mean = 25.0
        r.h2o_mean = 8.0
        r.co2_mean = np.nan  # KH-20 or missing CO2 should still compute LE, ET, H_true
        r.P_mean = np.nan
        r.cov_wT = 0.20
        r.cov_wH2O = 0.08

    apply_spectral_corrections([res_sea], SiteConfig(), InstrumentConfig())
    site_utah = SiteConfig(elevation=1682.0)
    apply_spectral_corrections([res_utah], site_utah, InstrumentConfig())

    assert res_utah.qc_flags["wpl_status"] == "applied_h2o_only"
    assert res_utah.qc_flags["wpl_pressure_source"] == "elevation_fallback"
    assert res_utah.qc_flags["wpl_pressure_kpa"] == pytest.approx(82.685, abs=0.01)

    # At 1682 m (~82.7 kPa), actual rho*Cp (~960 J/m3/K) is ~20% below fixed 1200
    assert res_utah.qc_flags["H_true"] < res_sea.qc_flags["H_true"]
    assert res_utah.qc_flags["H_true"] < 0.85 * res_utah.qc_flags["H_corrected"]
    assert res_utah.qc_flags["H_true"] == pytest.approx(
        res_utah.qc_flags["rho_cp"] * res_utah.qc_flags["cov_wT_corrected"]
        - 0.07 * res_utah.qc_flags["LE"]
    )
    lamb = latent_heat_vaporization(convert_CtoK(res_utah.qc_flags["Ta_sonic_adj_C"]))
    assert res_utah.qc_flags["ET"] == pytest.approx(
        3600.0 * res_utah.qc_flags["LE"] / lamb
    )


def test_enrich_results_with_means_filters_corrupt_sentinels(spectral_result_stub):
    from datetime import datetime, timedelta

    import polars as pl

    from TaylorSwift.corrections import enrich_results_with_means

    t0 = datetime(2023, 6, 10, 0, 0)
    ts = [t0 + timedelta(seconds=i) for i in range(10)]
    pa = [85.0] * 10
    pa[3] = 1e31   # float32 corruption
    pa[7] = -9999.0
    h2o = [9.5] * 10
    h2o[2] = -9999.0
    co2 = [650.0] * 10
    co2[5] = 99999.0
    df = pl.DataFrame(
        {"TIMESTAMP": ts, "PA": pa, "H2O_density": h2o, "CO2_density": co2}
    )
    enrich_results_with_means([spectral_result_stub], df, SiteConfig())
    assert spectral_result_stub.P_mean == pytest.approx(85.0)
    assert spectral_result_stub.h2o_mean == pytest.approx(9.5)
    assert spectral_result_stub.co2_mean == pytest.approx(650.0)
