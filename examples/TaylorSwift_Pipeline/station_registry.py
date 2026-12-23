"""Station registry and metadata loader for UGS Flux stations.

Combines:
  - Station folder -> AmeriFlux site_id + high-frequency Eddy *_Time_Series directories
  - D:\\FLUX\\database\\config\\<site_id>.ini (coordinates, site_name, igbp)
  - D:\\FLUX\\database\\dynamic_station_data_202610180955.csv (IRGASON heights, canopy height,
    install dates, sonic azimuths, latitude/longitude)
"""

from __future__ import annotations

import configparser
import csv
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

DRIVE_LETTER = "D"
DATA_DOWNLOADS_ROOT = Path(f"{DRIVE_LETTER}:/UGS_Flux/Data_Downloads")
FLUX_CONFIG_DIR = Path(f"{DRIVE_LETTER}:/FLUX/database/config")
DYNAMIC_STATION_CSV = Path(f"{DRIVE_LETTER}:/FLUX/database/dynamic_station_data_202610180955.csv")
DAILY_CROP_HEIGHT_CSV = Path(f"{DRIVE_LETTER}:/FLUX/database/daily_crop_height_202610180952.csv")
LUMPED_ROOT = DATA_DOWNLOADS_ROOT / "Lumped_Time_Series"
RESULTS_ROOT = DATA_DOWNLOADS_ROOT / "TaylorSwift_Results"


@dataclass
class HeightRecord:
    active_date: datetime | None
    value: float


@dataclass
class StationMeta:
    folder_name: str
    site_id: str
    site_name: str
    eddy_dirs: list[str]
    latitude: float = 0.0
    longitude: float = 0.0
    elevation: float = 0.0
    igbp: str = ""
    install_date: datetime | None = None
    z_measurement_default: float = 3.0
    z_canopy_default: float = 0.3
    sonic_azimuth_default: float = 0.0
    irgason_heights: list[HeightRecord] = field(default_factory=list)
    sonic_azimuths: list[HeightRecord] = field(default_factory=list)
    daily_canopy_heights: dict[str, float] = field(default_factory=dict)

    def get_z_measurement(self, timestamp: datetime | None = None) -> float:
        """Return active IRGASON/sonic measurement height [m] for a timestamp."""
        if not self.irgason_heights:
            return self.z_measurement_default
        if timestamp is None:
            return self.irgason_heights[-1].value
        dated = [r for r in self.irgason_heights if r.active_date is not None]
        if not dated:
            return self.irgason_heights[0].value
        dated.sort(key=lambda r: r.active_date)
        chosen = dated[0].value
        for rec in dated:
            if rec.active_date <= timestamp:
                chosen = rec.value
            else:
                break
        return chosen

    def get_z_canopy(self, timestamp: datetime | None = None) -> float:
        """Return daily crop/canopy height [m] for a timestamp, falling back to default."""
        if timestamp is not None and self.daily_canopy_heights:
            key = timestamp.strftime("%Y-%m-%d")
            if key in self.daily_canopy_heights:
                return self.daily_canopy_heights[key]
        return self.z_canopy_default

    def get_sonic_azimuth(self, timestamp: datetime | None = None) -> float:
        """Return active sonic azimuth [degrees clockwise from North] for a timestamp."""
        if not self.sonic_azimuths:
            return self.sonic_azimuth_default
        if timestamp is None:
            return self.sonic_azimuths[-1].value
        dated = [r for r in self.sonic_azimuths if r.active_date is not None]
        if not dated:
            return self.sonic_azimuths[0].value
        dated.sort(key=lambda r: r.active_date)
        chosen = dated[0].value
        for rec in dated:
            if rec.active_date <= timestamp:
                chosen = rec.value
            else:
                break
        return chosen


# Mapping of station directory name under DATA_DOWNLOADS_ROOT to
# (AmeriFlux site_id, list of high-frequency Eddy *_Time_Series subdirectories).
# Met-only logger folders (e.g., 45027_Time_Series, 21028_Time_Series) are excluded.
STATION_EDDY_DIRS: dict[str, tuple[str, list[str]]] = {
    "Bluff": ("US-UTJ", ["21020_Time_Series"]),
    "BSF": (
        "US-UTB",
        ["27736_Time_Series", "BFLAT_Time_Series", "TOA5_27736_Time_Series"],
    ),
    "Cedar_Mesa": ("US-CdM", ["21313_Time_Series", "TOA5_21313_Time_Series"]),
    "Desert_View_Myton": ("US-UTV", ["21311_Time_Series"]),
    "Dugout_Ranch": ("US-UTD", ["21314_Time_Series"]),
    "Escalante": ("US-UTE", ["21021_Time_Series"]),
    "Green_River": ("US-UTG", ["25415_Time_Series"]),
    "Juab": (
        "US-UTN",
        [
            "8441_Time_Series",
            "23861_Time_Series",
            "CR6Series_Time_Series",
            "Eddy 1_Time_Series",
            "Eddy-1_Time_Series",
            "TOA5_8442_Time_Series",
        ],
    ),
    "Matheson": (
        "US-UTM",
        [
            "8442_Time_Series",
            "21022_Time_Series",
            "21029_Time_Series",
            "8441_Time_Series",
        ],
    ),
    "Pelican_Lake": ("US-UTL", ["21315_Time_Series"]),
    "Phrag": (
        "US-UTP",
        ["8442_Time_Series", "8441_Time_Series", "TOA5_8441_Time_Series"],
    ),
    "Wellington": (
        "US-UTW",
        [
            "23861_Time_Series",
            "TOA5_23861_Time_Series",
            "TOB1_23861_Time_Series",
            "21025_Time_Series",
        ],
    ),
}


def _parse_float(val: str | None) -> float | None:
    if val is None:
        return None
    cleaned = val.strip().lstrip("'").strip('"').strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_date(val: str | None) -> datetime | None:
    if not val:
        return None
    cleaned = val.strip().strip('"')
    if not cleaned:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


def load_station_metadata(
    station_name: str,
    config_dir: Path = FLUX_CONFIG_DIR,
    dynamic_csv: Path = DYNAMIC_STATION_CSV,
    crop_height_csv: Path = DAILY_CROP_HEIGHT_CSV,
) -> StationMeta:
    """Load combined metadata for a station from INI config + dynamic station CSV."""
    if station_name not in STATION_EDDY_DIRS:
        available = ", ".join(sorted(STATION_EDDY_DIRS))
        raise ValueError(f"Unknown station '{station_name}'. Available: {available}")

    site_id, eddy_dirs = STATION_EDDY_DIRS[station_name]
    meta = StationMeta(
        folder_name=station_name,
        site_id=site_id,
        site_name=station_name.replace("_", " "),
        eddy_dirs=list(eddy_dirs),
    )

    # 1. Read INI file if present
    ini_path = config_dir / f"{site_id}.ini"
    if ini_path.exists():
        cp = configparser.ConfigParser()
        cp.read(ini_path, encoding="utf-8")
        if cp.has_section("METADATA"):
            sec = cp["METADATA"]
            meta.site_name = sec.get("site_name", meta.site_name)
            meta.igbp = sec.get("igbp", "")
            lat = _parse_float(sec.get("station_latitude"))
            lon = _parse_float(sec.get("station_longitude"))
            elev = _parse_float(sec.get("station_elevation"))
            if lat is not None:
                meta.latitude = lat
            if lon is not None:
                meta.longitude = lon
            if elev is not None:
                meta.elevation = elev

    # 2. Read dynamic_station_data CSV for IRGASON height, sonic azimuth, canopy height, install date
    if dynamic_csv.exists():
        irga_records: list[HeightRecord] = []
        azimuth_records: list[HeightRecord] = []
        canopy_vals: list[float] = []
        dates: list[datetime] = []
        with dynamic_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if (row.get("stationid") or "").strip() != site_id:
                    continue
                var = (row.get("variable_name") or "").strip()
                val = _parse_float(row.get("variable_value"))
                dt = _parse_date(row.get("active_date"))
                if dt is not None:
                    dates.append(dt)
                if var == "irgason" and val is not None:
                    irga_records.append(HeightRecord(active_date=dt, value=val))
                elif var == "sonic_azimuth" and val is not None:
                    azimuth_records.append(HeightRecord(active_date=dt, value=val % 360.0))
                elif var == "height_canopy" and val is not None:
                    canopy_vals.append(val)
                elif var == "latitude" and val is not None and meta.latitude == 0.0:
                    meta.latitude = val
                elif var == "longitude" and val is not None and meta.longitude == 0.0:
                    meta.longitude = val
                elif var == "altitude" and val is not None and meta.elevation == 0.0:
                    meta.elevation = val

        if dates:
            meta.install_date = min(dates)
        if irga_records:
            irga_records.sort(key=lambda r: r.active_date or datetime.min)
            meta.irgason_heights = irga_records
            meta.z_measurement_default = irga_records[0].value
        if azimuth_records:
            azimuth_records.sort(key=lambda r: r.active_date or datetime.min)
            meta.sonic_azimuths = azimuth_records
            meta.sonic_azimuth_default = azimuth_records[0].value
        if canopy_vals:
            meta.z_canopy_default = canopy_vals[0]

    # 3. Read daily_crop_height CSV (average across zones per date)
    if crop_height_csv.exists():
        date_sums: dict[str, list[float]] = {}
        with crop_height_csv.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if (row.get("stationid") or "").strip() != site_id:
                    continue
                dstr = (row.get("height_date") or "").strip()
                val = _parse_float(row.get("height_m"))
                if dstr and val is not None and val >= 0.0:
                    date_sums.setdefault(dstr, []).append(val)
        meta.daily_canopy_heights = {
            dstr: round(sum(vals) / len(vals), 4) for dstr, vals in date_sums.items()
        }

    return meta


def list_stations() -> list[str]:
    return sorted(STATION_EDDY_DIRS.keys())
