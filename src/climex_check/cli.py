"""Command-line demo for climex-check."""

from __future__ import annotations

import argparse
import numpy as np

from climex_check.pitfalls import (
    area_weighted_mean,
    calendar_expected_days,
    compare_pet_warming_sensitivity,
    compare_tx90p_naive_vs_zhang2005,
    generate_ar1_daily_temperature,
)


def run_demo() -> None:
    print("=== climex-check v0.1.0 | Silent Climate-Code Pitfall Demo ===\n")

    # 1. TX90p Zhang (2005) base-period jump averaged across 10 independent stationary AR(1) stations
    naive_in, naive_out, zhang_in, zhang_out = [], [], [], []
    for s in range(10):
        stationary = generate_ar1_daily_temperature(n_years=150, n_days=365, rho=0.8, seed=2026 + s)
        r = compare_tx90p_naive_vs_zhang2005(stationary, base_years=30, q=90.0, window=5)
        naive_in.append(r.naive_in_base_mean)
        naive_out.append(r.naive_out_base_mean)
        zhang_in.append(r.zhang_in_base_mean)
        zhang_out.append(r.zhang_out_base_mean)
    ni, no = float(np.mean(naive_in)), float(np.mean(naive_out))
    zi, zo = float(np.mean(zhang_in)), float(np.mean(zhang_out))
    print("[Pitfall 1] TX90p Base-Period Step-Jump (10-station mean, ZERO-TREND AR(1), rho=0.8)")
    print(f"  Naive in-base mean   : {ni:.2f}%")
    print(f"  Naive out-base mean  : {no:.2f}%  (spurious jump: {no - ni:+.2f} pp)")
    print(f"  Zhang05 in-base mean : {zi:.2f}%")
    print(f"  Zhang05 out-base mean: {zo:.2f}%  (residual diff: {zo - zi:+.2f} pp)\n")

    # 2. Thornthwaite vs Hargreaves PET under +2C warming
    tmean = np.array([2.0, 4.5, 9.5, 15.0, 20.5, 25.0, 27.5, 26.5, 21.5, 15.5, 8.5, 3.5])
    tmin = tmean - 5.0
    tmax = tmean + 5.0
    pet = compare_pet_warming_sensitivity(tmean, tmin, tmax, lat_deg=35.0, warming_delta_c=2.0)
    print("[Pitfall 2] SPEI PET Sensitivity Under +2.0 C Uniform Warming (35N)")
    print(f"  Thornthwaite PET increase : +{pet['thornthwaite_increase_pct']:.1f}%")
    print(f"  Hargreaves PET increase   : +{pet['hargreaves_increase_pct']:.1f}%")
    print(f"  Overestimation ratio      : {pet['overestimation_ratio']:.2f}x\n")

    # 3. Area weighting & CMIP6 calendars
    lat = np.linspace(-89.5, 89.5, 180)
    # Arctic-amplified synthetic warming trend (larger near poles)
    trend_2d = (1.0 + 2.5 * (np.abs(lat) / 90.0) ** 2)[:, None] * np.ones((1, 360))
    unw, w = area_weighted_mean(trend_2d, lat)
    print("[Pitfall 3] Global Mean Warming Trend: Unweighted vs cos(lat) Area-Weighted")
    print(f"  Unweighted mean : {unw:.3f} C/decade")
    print(f"  cos(lat) mean   : {w:.3f} C/decade  (bias: {unw - w:+.3f} C/decade)")
    print(
        f"  Leap-year 2020 days: standard={calendar_expected_days('standard', 2020)}, "
        f"noleap={calendar_expected_days('noleap', 2020)}, 360_day={calendar_expected_days('360_day', 2020)}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="climex-check")
    parser.add_argument("command", nargs="?", default="demo", choices=["demo"])
    args = parser.parse_args()
    if args.command == "demo":
        run_demo()


if __name__ == "__main__":
    main()
