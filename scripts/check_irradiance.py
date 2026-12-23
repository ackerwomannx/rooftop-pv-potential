"""
Check the irradiance chain of a site file before trusting the energy numbers.

1. Horizontal: the modelled monthly irradiation must reproduce the site's GHI (by construction).
2. Tilted (if the site file has reference_tilted_wh_m2_day): the plane tilted at the latitude,
   facing the equator, compared with that independent reference. For Porto Alegre and the
   Atlas Brasileiro de Energia Solar, the deviation stays within 3.2% in every month.
3. An example: a 100 m2 gable roof with an east-west ridge.

    python scripts/check_irradiance.py --site configs/porto_alegre.yaml
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rooftops.energy import DAYS, load_site, plane_irradiation_kwh_m2, roof_potential  # noqa: E402
from rooftops.orientation import Face, RoofEstimate  # noqa: E402


def compare(name, calc, ref):
    d = (calc / ref - 1) * 100
    print(f"{name} (kWh/m2 per month)\n  model:     {np.round(calc, 1)}\n  reference: {np.round(ref, 1)}")
    print(f"  deviation (%): {np.round(d, 1)}\n  annual {(calc.sum() / ref.sum() - 1) * 100:+.1f}%, "
          f"mean absolute {np.abs(d).mean():.1f}%, max {np.abs(d).max():.1f}%\n")


def monthly(values):
    return np.array([values[m - 1] * DAYS[m] / 1000 for m in range(1, 13)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", default="configs/porto_alegre.yaml")
    site = load_site(ap.parse_args().site)

    compare("Horizontal", plane_irradiation_kwh_m2(site, 0.0, 0.0), monthly(site.ghi_wh_m2_day))
    if site.reference_tilted_wh_m2_day:
        tilt = round(abs(site.latitude), 1)
        compare(f"Tilted at the latitude ({tilt} deg, facing the equator)",
                plane_irradiation_kwh_m2(site, tilt, site.equator_azimuth), monthly(site.reference_tilted_wh_m2_day))

    axis = 90.0   # east-west ridge: one face to the north, one to the south
    roof = RoofEstimate("simple", "gable", axis, [Face(0.0, 0.5), Face(180.0, 0.5)])
    p = roof_potential(site, 100.0, roof)
    print(f"Gable roof, 100 m2 projected, east-west ridge, tilt {site.roof_tilt_deg} deg:")
    for f in p["faces"]:
        print("  ", f)
    print(f"  {p['module_area_m2']:.1f} m2 of modules -> {p['annual_kwh']:.0f} kWh/year "
          f"({p['annual_kwh'] / (p['module_area_m2'] * site.efficiency):.0f} kWh/kWp)")


if __name__ == "__main__":
    main()
