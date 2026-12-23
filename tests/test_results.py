"""
Tests for TaylorSwift.results — tabular export of SpectralResult lists.
"""

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from TaylorSwift.results import (
    AMERIFLUX_FLUX_COLUMNS,
    SpectralResult,
    results_to_ameriflux_dataframe,
    results_to_ameriflux_file,
    results_to_csv,
    results_to_dataframe,
    results_to_parquet,
    spectra_to_dataframe,
)


def _make_result(i: int, n_bins: int = 8) -> SpectralResult:
    start = datetime(2024, 6, 1, 0, 0) + timedelta(minutes=30 * i)
    freq = np.logspace(-2, 1, n_bins)
    cosp = 0.5 * freq / (1 + 10 * freq) ** (7 / 3)
    return SpectralResult(
        timestamp_start=start,
        timestamp_end=start + timedelta(minutes=30),
        u_mean=5.0 + i,
        wind_dir=180.0,
        T_mean=20.0,
        ustar=0.3,
        L=-50.0,
        zL=-0.05,
        H=20.0 + i,
        sigma_u=0.8,
        sigma_v=0.5,
        sigma_w=0.3,
        sigma_T=0.2,
        sigma_co2=3.5,
        sigma_h2o=0.4,
        cov_wT=0.017,
        cov_wu=-0.09,
        cov_wCO2=-0.05,
        cov_wH2O=0.002,
        freq=freq,
        freq_nd=freq * 3.0 / 5.0,
        cosp_wT=cosp,
        ncosp_wT=cosp / 0.017,
        qc_flags={"cf_wT": 1.05 + 0.01 * i, "ustar_filter": False},
    )


class TestResultsToDataframe:
    def test_one_row_per_interval(self):
        results = [_make_result(i) for i in range(3)]
        df = results_to_dataframe(results)
        assert isinstance(df, pl.DataFrame)
        assert len(df) == 3

    def test_scalar_columns_present(self):
        df = results_to_dataframe([_make_result(0)])
        for col in (
            "timestamp_start",
            "timestamp_end",
            "u_mean",
            "ustar",
            "L",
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
        ):
            assert col in df.columns

    def test_values_roundtrip(self):
        results = [_make_result(i) for i in range(2)]
        df = results_to_dataframe(results)
        assert df["u_mean"].to_list() == [5.0, 6.0]
        assert df["H"].to_list() == [20.0, 21.0]
        assert df["timestamp_start"][0] == datetime(2024, 6, 1, 0, 0)

    def test_qc_flags_flattened(self):
        df = results_to_dataframe([_make_result(0)])
        assert "cf_wT" in df.columns
        assert "ustar_filter" in df.columns
        assert df["cf_wT"][0] == pytest.approx(1.05)

    def test_missing_qc_flag_is_null(self):
        res_with = _make_result(0)
        res_without = _make_result(1)
        res_without.qc_flags = {}
        df = results_to_dataframe([res_with, res_without])
        assert df["cf_wT"][0] == pytest.approx(1.05)
        assert df["cf_wT"][1] is None

    def test_array_qc_values_excluded(self):
        res = _make_result(0)
        res.qc_flags["some_array"] = np.arange(5)
        df = results_to_dataframe([res])
        assert "some_array" not in df.columns

    def test_include_qc_false(self):
        df = results_to_dataframe([_make_result(0)], include_qc=False)
        assert "cf_wT" not in df.columns
        assert "u_mean" in df.columns

    def test_empty_results(self):
        df = results_to_dataframe([])
        assert len(df) == 0
        assert "u_mean" in df.columns

    def test_nan_preserved_as_float(self):
        res = SpectralResult(timestamp_start=datetime(2024, 6, 1))
        df = results_to_dataframe([res])
        assert df["u_mean"].dtype == pl.Float64
        assert np.isnan(df["u_mean"][0])

    def test_sparse_qc_flag_after_100_rows(self):
        results = [_make_result(i) for i in range(110)]
        results[105].qc_flags["too_many_nans"] = False
        results[105].qc_flags["wpl_missing_prerequisites"] = "H_corrected"
        df = results_to_dataframe(results)
        assert len(df) == 110
        assert df["too_many_nans"].dtype == pl.Boolean
        assert df["too_many_nans"][0] is None
        assert df["too_many_nans"][105] is False
        assert df["wpl_missing_prerequisites"][105] == "H_corrected"


class TestSpectraToDataframe:
    def test_long_format_row_count(self):
        results = [_make_result(0, n_bins=8), _make_result(1, n_bins=6)]
        df = spectra_to_dataframe(results)
        assert len(df) == 14  # 8 + 6

    def test_columns(self):
        df = spectra_to_dataframe([_make_result(0)])
        for col in ("timestamp_start", "freq", "freq_nd", "cosp_wT", "ncosp_wT"):
            assert col in df.columns

    def test_empty_freq_interval_skipped(self):
        res = SpectralResult(timestamp_start=datetime(2024, 6, 1))
        df = spectra_to_dataframe([res, _make_result(0, n_bins=5)])
        assert len(df) == 5

    def test_missing_arrays_become_nan(self):
        # _make_result fills cosp_wT but not cosp_wu — mismatched arrays
        # must appear as NaN columns rather than raising.
        df = spectra_to_dataframe([_make_result(0)])
        assert df["cosp_wu"].is_nan().all()
        assert not df["cosp_wT"].is_nan().any()

    def test_empty_results(self):
        df = spectra_to_dataframe([])
        assert len(df) == 0
        assert "freq" in df.columns


class TestWriters:
    def test_csv_roundtrip(self, tmp_path):
        results = [_make_result(i) for i in range(2)]
        path = tmp_path / "fluxes.csv"
        df = results_to_csv(results, path)
        assert path.exists()
        back = pl.read_csv(path)
        assert len(back) == len(df) == 2
        assert back["u_mean"].to_list() == [5.0, 6.0]

    def test_parquet_roundtrip(self, tmp_path):
        results = [_make_result(i) for i in range(2)]
        path = tmp_path / "fluxes.parquet"
        df = results_to_parquet(results, path)
        back = pl.read_parquet(path)
        assert back.equals(df)

    def test_parquet_with_spectra(self, tmp_path):
        results = [_make_result(0, n_bins=4)]
        path = tmp_path / "fluxes.parquet"
        spectra_path = tmp_path / "spectra.parquet"
        results_to_parquet(results, path, spectra_path=spectra_path)
        assert spectra_path.exists()
        spectra = pl.read_parquet(spectra_path)
        assert len(spectra) == 4


class TestAmeriFluxExport:
    def test_exact_column_list_and_order(self):
        expected_cols = (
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
        assert AMERIFLUX_FLUX_COLUMNS == expected_cols
        empty_df = results_to_ameriflux_dataframe([])
        assert tuple(empty_df.columns) == expected_cols

    def test_end_to_end_ameriflux_units_and_file_format(self, tmp_path):
        import pandas as pd

        import TaylorSwift as tswift

        rng = np.random.default_rng(2026)
        n = 36_000  # 1 hour at 10 Hz
        t0 = datetime(2026, 2, 25, 10, 0)
        ts = [t0 + timedelta(milliseconds=100 * i) for i in range(n)]
        w = rng.normal(0.0, 0.75, n)
        u = 5.0 + rng.normal(0.0, 1.70, n) - 0.25 * w
        v = rng.normal(0.0, 1.65, n)
        t_sonic = 15.4 + 0.12 * w + rng.normal(0.0, 0.50, n)
        co2_dens = 640.0 - 0.50 * w + rng.normal(0.0, 1.25, n)  # mg m-3 (~431 ppm, FC ~ -2 umol m-2 s-1 after WPL)
        h2o_dens = 4.65 + 0.04 * w + rng.normal(0.0, 0.13, n)   # g m-3 (~7.6 mmol/mol at 81.7 kPa)

        raw_df = pl.DataFrame(
            {
                "TIMESTAMP": ts,
                "Ux": u,
                "Uy": v,
                "Uz": w,
                "T_SONIC": t_sonic,
                "CO2_density": co2_dens,
                "H2O_density": h2o_dens,
                "PA": np.full(n, 81.67),
                "TA_1_1_1": np.full(n, 13.91),
                "RH_1_1_1": np.full(n, 38.68),
                "CO2_sig_strgth": np.linspace(0.968, 0.99, n),
                "H2O_sig_strgth": np.linspace(0.953, 0.98, n),
            }
        )
        cfg = tswift.SiteConfig(
            z_measurement=7.9,
            z_canopy=2.5,
            latitude=37.5247,
            elevation=1870.0,
            sampling_freq=10.0,
            averaging_period=60.0,
        )
        inst = tswift.InstrumentConfig(model="IRGASON", irga_type="open_path")
        results = tswift.process_file(raw_df, cfg)
        results = tswift.enrich_results_with_means(results, raw_df, cfg)
        results = tswift.apply_spectral_corrections(results, cfg, inst)

        out_file = tmp_path / "Cedar_Mesa_Flux_AmeriFluxFormat.dat"
        af_df = results_to_ameriflux_file(
            results, out_file, site_config=cfg, sonic_azimuth=265.0
        )
        assert out_file.exists()
        assert len(af_df) == 1

        # Verify quoted-header single-line format and -9999 compatibility
        raw_lines = out_file.read_text(encoding="utf-8").splitlines()
        assert raw_lines[0].startswith('"TIMESTAMP_START","TIMESTAMP_END","CO2","CO2_SIGMA"')
        assert len(raw_lines) == 2

        parsed = pd.read_csv(out_file, na_values=["-9999", "-9999.0"])
        row = parsed.iloc[0]
        assert int(row["TIMESTAMP_START"]) == 202602251000
        assert int(row["TIMESTAMP_END"]) == 202602251100
        assert 400.0 < row["CO2"] < 460.0
        assert 0.5 < row["CO2_SIGMA"] < 1.5
        assert 6.5 < row["H2O"] < 8.5
        assert 0.1 < row["H2O_SIGMA"] < 0.4
        assert -5.0 < row["FC"] < -0.5  # daytime uptake [umol m-2 s-1]
        assert row["LE"] > 20.0
        assert row["ET"] > 0.02
        assert row["H"] > 50.0
        for flag_col in (
            "FC_SSITC_TEST",
            "LE_SSITC_TEST",
            "ET_SSITC_TEST",
            "H_SSITC_TEST",
            "TAU_SSITC_TEST",
        ):
            assert 1 <= int(row[flag_col]) <= 9
        assert row["WD"] == pytest.approx(265.0, abs=5.0)
        assert row["WS"] > row["U"] > 4.5
        assert row["WS_MAX"] > row["WS"]
        assert row["TAU"] > 0.0
        assert row["ZL"] * row["MO_LENGTH"] == pytest.approx(cfg.z_eff, rel=1e-5)
        assert row["V"] == 0.0
        assert row["W"] == 0.0
        assert row["PA"] == pytest.approx(81.67, rel=1e-4)
        assert row["TA_1_1_1"] == pytest.approx(13.91, rel=1e-4)
        assert row["RH_1_1_1"] == pytest.approx(38.68, rel=1e-4)
        assert 8.0 < row["VPD"] < 14.0  # hPa
        assert row["FETCH_90"] > row["FETCH_55"] > row["FETCH_40"] > row["FETCH_MAX"] > 0.0
        assert row["PBLH"] > 1000.0
        assert row["CO2_sig_strgth_Min"] == pytest.approx(0.968, rel=1e-4)
        assert row["H2O_sig_strgth_Min"] == pytest.approx(0.953, rel=1e-4)

    def test_missing_co2_kh20_writes_sentinel_9999(self, tmp_path):
        res = _make_result(0)
        res.sigma_co2 = np.nan
        res.co2_mean = np.nan
        res.h2o_mean = 5.0
        res.P_mean = 85.0
        res.qc_flags.update(
            {
                "LE": 120.0,
                "ET": 0.175,
                "H_true": 150.0,
                "rn_uw": 0.08,
                "rn_wT": 0.10,
                "rn_wH2O": 0.12,
            }
        )
        flux_df = results_to_dataframe([res]).with_columns(
            pl.lit(227.0).alias("sonic_azimuth_deg"),
            pl.lit(3.66).alias("z_measurement_m"),
            pl.lit(0.30).alias("z_canopy_m"),
            pl.lit(40.1264).alias("latitude_deg"),
        )
        out_file = tmp_path / "KH20_Flux_AmeriFluxFormat.dat"
        af_df = results_to_ameriflux_file(flux_df, out_file)
        assert af_df["CO2"][0] is None
        assert af_df["CO2_SIGMA"][0] is None
        assert af_df["FC"][0] is None
        assert af_df["FC_SSITC_TEST"][0] is None
        assert af_df["LE"][0] == pytest.approx(120.0)
        assert af_df["WD"][0] == pytest.approx((227.0 - 180.0) % 360.0)
        text = out_file.read_text(encoding="utf-8").splitlines()[1]
        fields = dict(zip(AMERIFLUX_FLUX_COLUMNS, text.split(","), strict=True))
        assert fields["CO2"] == "-9999"
        assert fields["CO2_SIGMA"] == "-9999"
        assert fields["FC"] == "-9999"
        assert fields["FC_SSITC_TEST"] == "-9999"
        assert fields["CO2_sig_strgth_Min"] == "-9999"
        assert fields["LE"] != "-9999"
