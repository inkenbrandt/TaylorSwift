"""Configuration models used across spectral and flux-processing pipelines."""

from dataclasses import dataclass, field

import numpy as np

from .constants import CP_DRY_AIR, G0, K_VON_KARMAN, MOLAR_MASS, R_GAS, R_SPECIFIC

__all__ = [
    "FluxConfig",
    "SiteConfig",
    "InstrumentConfig",
    "ProcessingConfig",
    "PlottingConfig",
]

_DEFAULT_DESPIKE_FIELDS = ["Ux", "Uy", "Uz", "Ts", "volt_KH20", "Pr", "Rh", "pV"]

_DEFAULT_PARAMETERS = {
    "Ea": ["Actual Vapor Pressure", "kPa"],
    "LnKH": ["Natural Log of Krypton Hygrometer Output", "ln(mV)"],
    "Pr": ["Air Pressure", "Pa"],
    "Ta": ["Air Temperature", "K"],
    "Ts": ["Sonic Temperature", "K"],
    "Ux": ["X Component of Wind Speed", "m/s"],
    "Uy": ["Y Component of Wind Speed", "m/s"],
    "Uz": ["Z Component of Wind Speed", "m/s"],
    "E": ["Vapor Pressure", "kPa"],
    "Q": ["Specific Humidity", "unitless"],
    "pV": ["Water Vapor Density", "kg/m^3"],
    "Sd": ["Entropy of Dry Air", "J/K"],
    "Tsa": ["Absolute Air Temperature Derived from Sonic Temperature", "K"],
}


@dataclass
class FluxConfig:
    meter_type: str = "IRGASON"
    sonic_dir: float = 225.0
    UHeight: float = 3.52
    PathDist_U: float = 0.0
    lag: int = 10
    Rv: float = R_SPECIFIC["water_vapor"]
    Rd: float = R_SPECIFIC["dry_air"]
    Ru: float = R_GAS
    Cpd: float = CP_DRY_AIR
    g: float = G0
    von_karman: float = K_VON_KARMAN
    Co: float = 0.21
    Mo: float = 0.032
    Cpw: float = 1952.0
    Cw: float = 4218.0
    epsilon: float = MOLAR_MASS["h2o"] / MOLAR_MASS["air_dry"]

    MU_WPL: float = MOLAR_MASS["air_dry"] / MOLAR_MASS["h2o"]

    XKH20: float = 1.412
    XKwC1: float = -0.152214126
    XKwC2: float = -0.001667836
    Kw: float = 1.0
    Ko: float = -0.0045

    direction_bad_min: float = 0.0
    direction_bad_max: float = 360.0

    despikefields: list[str] = field(
        default_factory=lambda: list(_DEFAULT_DESPIKE_FIELDS)
    )

    parameters: dict[str, list[str]] = field(
        default_factory=lambda: {k: list(v) for k, v in _DEFAULT_PARAMETERS.items()}
    )
    # Set by the pipeline; preserve the existing constructor signature.
    apply_kh20_oxygen: bool = field(default=False, init=False, repr=False, compare=False)


# ---------------------------------------------------------------------------
# Site configuration
# ---------------------------------------------------------------------------
@dataclass
class SiteConfig:
    """
    Physical parameters for the sonic anemometer and gas analyser.

    Default values are for the Campbell Scientific IRGASON (integrated
    open-path sonic anemometer + CO₂/H₂O gas analyser).

    Attributes
    ----------
    sonic_path_length
        Path length of the sonic anemometer [m].
    sonic_path_separation
        Separation between horizontal paths [m].
    irga_path_length
        Optical path length of the gas analyser [m].
    irga_path_diameter
        Optical path diameter of the gas analyser [m].
    sensor_separation_lateral
        Lateral separation perpendicular to wind [m].
    sensor_separation_longitudinal
        Longitudinal separation parallel to wind [m].
    sensor_separation_vertical
        Vertical separation [m].
    tau_sonic_T
        Time constant for sonic temperature [s].
    tau_co2
        Time constant for CO₂ sensor response [s].
    tau_h2o
        Time constant for H₂O sensor response [s].
    tau_T
        Time constant for sonic T response [s].
    irga_type
        Type of gas analyser ('open_path' or 'enclosed_path').
    model
        Instrument model name.
    """

    z_measurement: float = 3.0  # measurement height [m]
    z_canopy: float = 0.3  # canopy height [m]
    d: float | None = None  # displacement height [m]  (default: 2/3 * z_canopy)
    z0: float | None = None  # roughness length [m]     (default: 0.1 * z_canopy)
    latitude: float = 0.0  # site latitude [deg]
    longitude: float = 0.0  # site longitude [deg]
    elevation: float | None = None  # site elevation above sea level [m]
    sampling_freq: float = 20.0  # Hz
    averaging_period: float = 30.0  # minutes
    max_lag_seconds: float = 0.0  # scalar cross-covariance lag search window [s]

    # --- Sonic anemometer ---
    sonic_path_length: float = 0.10  # sonic path length [m]
    # IRGASON: ~10 cm vertical path
    sonic_path_separation: float = 0.0  # separation between horizontal paths [m]
    # IRGASON: integrated, effectively 0

    # --- Gas analyser (IRGA) ---
    irga_path_length: float = 0.154  # optical path length [m]
    # IRGASON: 15.4 cm
    irga_path_diameter: float = 0.005  # optical path diameter [m]

    # --- Sensor separation ---
    # Distance between sonic measurement volume and IRGA measurement volume.
    # For IRGASON these are co-located, so separation ≈ 0.
    sensor_separation_lateral: float = 0.0  # perpendicular to wind [m]
    sensor_separation_longitudinal: float = 0.0  # parallel to wind [m]
    sensor_separation_vertical: float = 0.0  # vertical [m]

    # --- Time constants ---
    # First-order response time constants for the sensors.
    tau_sonic_T: float = 0.0  # sonic temperature [s] (essentially 0)
    tau_co2: float = 0.1  # CO₂ sensor response [s]
    # IRGASON: ~0.1 s at 20 Hz
    tau_h2o: float = 0.1  # H₂O sensor response [s]
    tau_T: float = 0.0  # sonic T response [s] (virtual instant)

    # --- Instrument type ---
    irga_type: str = "open_path"  # 'open_path' or 'enclosed_path'
    model: str = "IRGASON"  # instrument model name

    min_finite_fraction: dict[str, float] = field(
        default_factory=lambda: {
            key: 0.95 for key in ("u", "v", "w", "T", "co2", "h2o")
        }
    )
    max_gap_seconds: float = 1.0
    endpoint_policy: str = "reject"  # or "nearest"

    @property
    def sensor_separation_total(self) -> float:
        """Total sensor separation distance [m]."""
        return np.sqrt(
            self.sensor_separation_lateral**2
            + self.sensor_separation_longitudinal**2
            + self.sensor_separation_vertical**2
        )

    def __post_init__(self):
        if self.d is None:
            self.d = (2.0 / 3.0) * self.z_canopy
        if self.z0 is None:
            self.z0 = 0.1 * self.z_canopy
        self.validate()

    def validate(self):
        """Validate spectral settings, including after caller mutation."""
        for name in ("sampling_freq", "averaging_period", "z_measurement"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in (
            "z_canopy",
            "d",
            "z0",
            "tau_sonic_T",
            "tau_T",
            "tau_co2",
            "tau_h2o",
            "max_gap_seconds",
            "max_lag_seconds",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.elevation is not None and (
            not np.isfinite(self.elevation) or not -500.0 <= self.elevation <= 9000.0
        ):
            raise ValueError("elevation must be finite and in [-500, 9000] m")
        if not np.isfinite(self.z_eff) or self.z_eff <= 0:
            raise ValueError("effective measurement height must be finite and positive")
        if self.endpoint_policy not in ("reject", "nearest"):
            raise ValueError("endpoint_policy must be 'reject' or 'nearest'")
        if set(self.min_finite_fraction) != {"u", "v", "w", "T", "co2", "h2o"}:
            raise ValueError("min_finite_fraction must specify u, v, w, T, co2, h2o")
        for key, value in self.min_finite_fraction.items():
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"min_finite_fraction[{key!r}] must be in (0, 1]")

    @property
    def z_eff(self) -> float:
        """Effective measurement height above displacement height."""
        return self.z_measurement - self.d  # type: ignore

    @property
    def elevation_pressure_kpa(self) -> float:
        """Barometric pressure [kPa] from site elevation, or 101.3 kPa if unset."""
        if self.elevation is None:
            return 101.3
        elev = max(0.0, float(self.elevation))
        return round(101.325 * (1.0 - 2.25577e-5 * elev) ** 5.25588, 3)


# Backward-compatible alias: instrument parameters are represented by SiteConfig.
InstrumentConfig = SiteConfig


# Processing parameters
class ProcessingConfig:
    """Default configuration for flux processing"""

    # Time parameters
    AVERAGING_INTERVAL = 1800  # Default averaging interval (seconds)
    SUBINTERVAL = 300  # Sub-interval for stationarity test (seconds)

    # Spectral correction parameters
    FREQ_RESPONSE = {
        "low_freq_cutoff": 0.0001,  # Hz
        "high_freq_cutoff": 5.0,  # Hz
        "num_freq_points": 1000,  # Number of frequency points
    }

    # Despiking parameters
    DESPIKE = {
        "z_threshold": 3.5,  # Z-score threshold for spike detection
        "window_size": 100,  # Window size for moving statistics
    }

    # Rotation parameters
    ROTATION = {
        "max_rotation_angle": 15.0,  # Maximum rotation angle (degrees)
        "num_sectors": 36,  # Number of wind sectors for planar fit
    }

    # Storage flux parameters
    STORAGE = {
        "num_heights": 1,  # Number of measurement heights
        "integration_method": "linear",  # Profile integration method
    }

    # Webb corrections
    DENSITY_CORRECTION = {
        "apply_wpl": True,  # Apply WPL corrections
        "use_measured_h2o": True,  # Use measured H2O for density corrections
    }


# Plotting parameters
class PlottingConfig:
    """Default configuration for plotting"""

    COLORS = {
        "co2_flux": "#1f77b4",
        "h2o_flux": "#2ca02c",
        "heat_flux": "#d62728",
        "momentum_flux": "#9467bd",
    }

    FIGURE_SIZE = (10, 6)
    DPI = 100
    FONT_SIZE = 12
    LINE_WIDTH = 1.5
