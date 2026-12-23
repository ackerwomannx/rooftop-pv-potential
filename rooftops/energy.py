"""
Monthly photovoltaic energy of a roof:  E_m = A * eta * H_t * PR

- A:   module area. Projected roof area (pixels x GSD^2) split among the faces, divided by
       cos(tilt) on pitched roofs, times a packing factor (0.98 pitched, 0.70 flat, with modules
       at 15 degrees on flat roofs; Gagnon et al., 2016, NREL/TP-6A20-65298). As in that report,
       faces pointing to the pole and faces under 10 m2 are left out. Setbacks, obstacles and
       shading are not subtracted: the result is a technical potential, an upper bound.
- eta: module efficiency.
- H_t: monthly irradiation on the plane of the face. A clear-sky profile (Ineichen, pvlib) on
       the 15th of each month is scaled so that its daily global and diffuse horizontal
       irradiation match the site's monthly means; direct normal irradiance follows from
       closure, (GHI - DHI) / cos(zenith); the profile is transposed to the plane with the
       Hay-Davies model (albedo 0.25). Monthly value = representative day x days in month.
- PR:  performance ratio (system losses).

Site values (location, monthly GHI and DHI) and system parameters come from a YAML file, see
configs/porto_alegre.yaml. With the Atlas Brasileiro de Energia Solar values for Porto Alegre,
this chain reproduces the Atlas irradiation on a north-facing plane tilted at the latitude
within 3.2% in every month (scripts/check_irradiance.py).

The face azimuth convention is 0 = north, clockwise. Flat-roof modules face the equator.
"""
import calendar
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import pvlib
import yaml

from .orientation import RoofEstimate

DAYS = {m: calendar.monthrange(2025, m)[1] for m in range(1, 13)}   # non-leap year


@dataclass(frozen=True)
class Site:
    name: str
    latitude: float
    longitude: float
    altitude_m: float
    timezone: str
    ghi_wh_m2_day: tuple      # 12 monthly means of daily global horizontal irradiation
    dhi_wh_m2_day: tuple      # 12 monthly means of daily diffuse horizontal irradiation
    efficiency: float = 0.225
    performance_ratio: float = 0.75
    roof_tilt_deg: float = 16.7
    flat_module_tilt_deg: float = 15.0
    packing_pitched: float = 0.98
    packing_flat: float = 0.70
    min_face_area_m2: float = 10.0
    excluded_half_width_deg: float = 67.5   # pole-facing faces within this of the pole are left out
    reference_tilted_wh_m2_day: tuple | None = None   # optional check: plane tilted at latitude

    @property
    def equator_azimuth(self) -> float:
        return 0.0 if self.latitude < 0 else 180.0

    def usable(self, azimuth: float) -> bool:
        pole = (self.equator_azimuth + 180.0) % 360.0
        d = abs((azimuth - pole + 180.0) % 360.0 - 180.0)
        return d > self.excluded_half_width_deg


def load_site(path: str) -> Site:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("ghi_wh_m2_day", "dhi_wh_m2_day", "reference_tilted_wh_m2_day"):
        if cfg.get(key) is not None:
            if len(cfg[key]) != 12:
                raise ValueError(f"{key} needs 12 monthly values, got {len(cfg[key])}")
            cfg[key] = tuple(float(v) for v in cfg[key])
    return Site(**cfg)


@lru_cache(maxsize=8)
def _profiles(site: Site) -> dict:
    out = {}
    for month in range(1, 13):
        times = pd.date_range(f"2024-{month:02d}-15 00:00", periods=96, freq="15min", tz=site.timezone)
        sol = pvlib.solarposition.get_solarposition(times, site.latitude, site.longitude, site.altitude_m)
        zenith = sol["apparent_zenith"]
        linke = pvlib.clearsky.lookup_linke_turbidity(times, site.latitude, site.longitude)
        am_abs = pvlib.atmosphere.get_absolute_airmass(pvlib.atmosphere.get_relative_airmass(zenith),
                                                       pvlib.atmosphere.alt2pres(site.altitude_m))
        cs = pvlib.clearsky.ineichen(zenith, am_abs, linke, altitude=site.altitude_m)

        def scale(series, target):
            series = series.clip(lower=0)
            daily = series.sum() * 0.25   # Wh/m2 per day (15-minute steps)
            return series * (target / daily) if daily > 0 else series * 0.0

        ghi = scale(cs["ghi"], site.ghi_wh_m2_day[month - 1])
        dhi = np.minimum(scale(cs["dhi"], site.dhi_wh_m2_day[month - 1]), ghi)
        cosz = np.cos(np.radians(zenith)).clip(lower=0.05)
        dni = ((ghi - dhi) / cosz).where(zenith < 88.0, 0.0).clip(lower=0)
        out[month] = (times, sol, ghi, dni, dhi)
    return out


@lru_cache(maxsize=8192)
def _monthly_kwh_m2(site: Site, tilt: float, azimuth: float) -> tuple:
    values = []
    for month, (times, sol, ghi, dni, dhi) in _profiles(site).items():
        total = pvlib.irradiance.get_total_irradiance(
            surface_tilt=tilt, surface_azimuth=azimuth,
            solar_zenith=sol["apparent_zenith"], solar_azimuth=sol["azimuth"],
            dni=dni, ghi=ghi, dhi=dhi, dni_extra=pvlib.irradiance.get_extra_radiation(times),
            airmass=pvlib.atmosphere.get_relative_airmass(sol["apparent_zenith"]), model="haydavies")
        values.append(float(total["poa_global"].clip(lower=0).sum() * 0.25) * DAYS[month] / 1000.0)
    return tuple(values)


def plane_irradiation_kwh_m2(site: Site, tilt: float, azimuth: float) -> np.ndarray:
    """H_t of each month (Jan..Dec), kWh/m2. Azimuth rounded to 1 degree (cached)."""
    return np.array(_monthly_kwh_m2(site, round(float(tilt), 1), round(float(azimuth)) % 360))


def projected_area_m2(mask: np.ndarray, gsd_m: float) -> float:
    return float(np.count_nonzero(mask)) * gsd_m ** 2


def roof_potential(site: Site, area_proj_m2: float, roof: RoofEstimate,
                   roof_tilt_deg: float | None = None) -> dict:
    """Technical potential of one roof: per-face detail, monthly and annual energy (kWh)."""
    tilt_roof = site.roof_tilt_deg if roof_tilt_deg is None else roof_tilt_deg
    out = {"roof_type": roof.roof_type, "area_proj_m2": round(area_proj_m2, 2), "module_area_m2": 0.0,
           "faces": [], "monthly_kwh": None, "annual_kwh": None}
    if not roof.faces:
        return out
    monthly = np.zeros(12)
    for face in roof.faces:
        proj = area_proj_m2 * face.area_fraction
        if roof.roof_type == "flat":
            tilt, azimuth, packing, area = site.flat_module_tilt_deg, site.equator_azimuth, site.packing_flat, proj
        else:
            tilt, azimuth, packing = tilt_roof, face.azimuth_deg, site.packing_pitched
            area = proj / np.cos(np.radians(tilt))
        used = proj >= site.min_face_area_m2 and site.usable(azimuth)
        modules = packing * area if used else 0.0
        energy = modules * site.efficiency * plane_irradiation_kwh_m2(site, tilt, azimuth) * site.performance_ratio
        monthly += energy
        out["module_area_m2"] += modules
        out["faces"].append({"azimuth_deg": round(azimuth, 1), "tilt_deg": tilt, "area_proj_m2": round(proj, 2),
                             "used": bool(used), "module_area_m2": round(float(modules), 2),
                             "annual_kwh": round(float(energy.sum()), 1)})
    out["module_area_m2"] = round(out["module_area_m2"], 2)
    out["monthly_kwh"] = [round(float(v), 2) for v in monthly]
    out["annual_kwh"] = round(float(monthly.sum()), 1)
    return out
