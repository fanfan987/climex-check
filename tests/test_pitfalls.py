"""Scientific verification tests for climex-check pitfalls."""

import numpy as np
import pytest

from climex_check.pitfalls import (
    area_weighted_mean,
    calendar_expected_days,
    compare_pet_warming_sensitivity,
    compare_tx90p_naive_vs_zhang2005,
    convert_precip_flux_to_mm_per_day,
    generate_ar1_daily_temperature,
)


def test_zhang2005_eliminates_tx90p_base_period_jump() -> None:
    """On a stationary AR(1) daily Tmax series (rho=0.8), naive TX90p exhibits an upward
    step-jump out-of-base, whereas Zhang (2005) leave-one-out bootstrap removes the bias.
    """
    naive_jumps = []
    zhang_jumps = []
    in_base_corrections = []
    for seed in range(10):
        # 30 base years + 120 out-of-base years reduces out-of-base sampling noise
        stationary = generate_ar1_daily_temperature(n_years=150, n_days=365, rho=0.8, seed=2026 + seed)
        res = compare_tx90p_naive_vs_zhang2005(stationary, base_years=30, q=90.0, window=5)
        naive_jumps.append(res.naive_step_jump_pct)
        zhang_jumps.append(res.zhang_step_jump_pct)
        in_base_corrections.append(res.zhang_in_base_mean - res.naive_in_base_mean)

    mean_naive_jump = float(np.mean(naive_jumps))
    mean_zhang_jump = float(np.mean(zhang_jumps))
    mean_correction = float(np.mean(in_base_corrections))

    assert mean_correction > 0.55, f"Expected strong positive bootstrap correction, got {mean_correction:.3f}"
    assert mean_naive_jump > 0.40, f"Expected significant naive jump, got {mean_naive_jump:.3f}"
    assert abs(mean_zhang_jump) < 0.30, f"Expected near-zero Zhang05 jump, got {mean_zhang_jump:.3f}"
    assert abs(mean_zhang_jump) < abs(mean_naive_jump) * 0.5


def test_thornthwaite_overestimates_pet_warming_response() -> None:
    """Under +2 C uniform warming, Thornthwaite PET rises much faster than Hargreaves PET."""
    tmean = np.array([2.0, 4.5, 9.5, 15.0, 20.5, 25.0, 27.5, 26.5, 21.5, 15.5, 8.5, 3.5])
    tmin = tmean - 5.0
    tmax = tmean + 5.0

    pet = compare_pet_warming_sensitivity(tmean, tmin, tmax, lat_deg=35.0, warming_delta_c=2.0)
    assert pet["thornthwaite_increase_pct"] > pet["hargreaves_increase_pct"] * 1.5
    assert pet["overestimation_ratio"] > 1.5


def test_cos_lat_area_weighting_reduces_polar_amplification_bias() -> None:
    """Unweighted spatial mean overestimates global average when polar trends are larger."""
    lat = np.linspace(-89.5, 89.5, 180)
    polar_amplified = (1.0 + 3.0 * (np.abs(lat) / 90.0) ** 2)[:, None] * np.ones((1, 72))
    unweighted, weighted = area_weighted_mean(polar_amplified, lat)
    assert unweighted - weighted > 0.35


def test_cmip6_calendars_and_precip_unit_conversion() -> None:
    assert calendar_expected_days("standard", 2020) == 366
    assert calendar_expected_days("noleap", 2020) == 365
    assert calendar_expected_days("360_day", 2020) == 360
    assert float(convert_precip_flux_to_mm_per_day(1e-4)) == pytest.approx(8.64, rel=1e-6)
