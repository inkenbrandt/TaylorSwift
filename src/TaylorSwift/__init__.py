"""
TaylorSwift — Eddy Covariance Cospectral Analysis.
"""

from importlib import import_module

# The distribution is published as `taylorswift-spectra` because the import
# name was already claimed on PyPI by an unrelated project, so the version
# has to be looked up under the distribution name rather than `__name__`.
_DISTRIBUTION_NAME = "taylorswift-spectra"

_EXPORTS = {
    # Standalone spectral diagnostics and response models
    "ECSystem": (".ec_spectral", "ECSystem"),
    "fit_cospectrum": (".ec_spectral", "fit_cospectrum"),
    "correction_factor_integral": (".ec_spectral", "correction_factor_integral"),
    "correction_factor_analytical": (".ec_spectral", "correction_factor_analytical"),
    "correction_uncertainty": (".ec_spectral", "correction_uncertainty"),
    "equivalent_time_constants": (".ec_spectral", "equivalent_time_constants"),
    "correct_flux_table": (".ec_spectral", "correct_flux_table"),

    # Core spectral computation
    "compute_cospectrum": (".cospectra", "compute_cospectrum"),
    "compute_spectrum": (".cospectra", "compute_spectrum"),
    "rotate_wind": (".rotations", "rotate_wind"),
    "process_interval": (".core", "process_interval"),
    "process_file": (".core", "process_file"),
    "SiteConfig": (".config", "SiteConfig"),
    # Results and tabular export
    "AMERIFLUX_FLUX_COLUMNS": (".results", "AMERIFLUX_FLUX_COLUMNS"),
    "SpectralResult": (".results", "SpectralResult"),
    "FluxResult": (".results", "FluxResult"),
    "results_to_ameriflux_dataframe": (".results", "results_to_ameriflux_dataframe"),
    "results_to_ameriflux_file": (".results", "results_to_ameriflux_file"),
    "results_to_dataframe": (".results", "results_to_dataframe"),
    "spectra_to_dataframe": (".results", "spectra_to_dataframe"),
    "results_to_csv": (".results", "results_to_csv"),
    "results_to_parquet": (".results", "results_to_parquet"),
    # File I/O
    "read_toa5": (".io", "read_toa5"),
    "compile_toa5": (".io", "compile_toa5"),
    "scan_toa5_directory": (".io", "scan_toa5_directory"),
    # Corrections
    "InstrumentConfig": (".config", "InstrumentConfig"),
    "wpl_correction": (".corrections", "wpl_correction"),
    "apply_spectral_corrections": (".corrections", "apply_spectral_corrections"),
    "compute_spectral_correction_factor": (
        ".corrections",
        "compute_spectral_correction_factor",
    ),
    "horst_analytical_correction": (".corrections", "horst_analytical_correction"),
    "combined_transfer_function": (
        ".transfer_functions",
        "combined_transfer_function",
    ),
    "kaimal_cospec_model": (".transfer_functions", "kaimal_cospec_model"),
    "enrich_results_with_means": (".corrections", "enrich_results_with_means"),
    # Legacy CalcFlux pipelines
    "run_irga": (".pipelines", "run_irga"),
    "run_kh20": (".pipelines", "run_kh20"),
    "CalcFlux": (".compat", "CalcFlux"),
    # Despiking
    "ukde_despike": (".despike", "ukde_despike"),
    "polars_ukde_despike": (".despike", "polars_ukde_despike"),
    "despike_dataframe": (".despike", "despike_dataframe"),
    # Plotting
    "plot_cospectra": (".plotting", "plot_cospectra"),
    "plot_spectra": (".plotting", "plot_spectra"),
    "plot_ogive": (".plotting", "plot_ogive"),
    # Raw-data screening (Vickers & Mahrt 1997)
    "ScreeningConfig": (".screening", "ScreeningConfig"),
    "vickers_mahrt_screen": (".screening", "vickers_mahrt_screen"),
    # Data quality and stability
    "fit_inertial_slope": (".data_quality", "fit_inertial_slope"),
    "stationarity_test": (".data_quality", "stationarity_test"),
    "run_qc": (".data_quality", "run_qc"),
    "QualityFlag": (".data_quality", "QualityFlag"),
    "StabilityParameters": (".data_quality", "StabilityParameters"),
    "StationarityTest": (".data_quality", "StationarityTest"),
    "DataQuality": (".data_quality", "DataQuality"),
    "quality_filter": (".data_quality", "quality_filter"),
    # Constants and configuration
    "SurfaceType": (".constants", "SurfaceType"),
    "Hemisphere": (".constants", "Hemisphere"),
    "QualityThreshold": (".constants", "QualityThreshold"),
    "get_displacement_height": (".constants", "get_displacement_height"),
    "get_roughness_length": (".constants", "get_roughness_length"),
    "FluxConfig": (".config", "FluxConfig"),
    "ProcessingConfig": (".config", "ProcessingConfig"),
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    # Resolved lazily, like the exports below: importing `importlib.metadata`
    # costs more than the attribute is usually worth, and reading it walks
    # the install metadata on disk.
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            value = version(_DISTRIBUTION_NAME)
        except PackageNotFoundError:
            # Running from a source tree that was never installed.
            value = "0.0.0.dev0"
        globals()["__version__"] = value
        return value

    if name not in _EXPORTS:
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

    module_name, attr_name = _EXPORTS[name]
    module = import_module(module_name, package=__name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__():
    # `__version__` is listed explicitly: it only enters globals() once it has
    # been accessed, but it should always be discoverable.
    return sorted(set(globals()) | set(__all__) | {"__version__"})
