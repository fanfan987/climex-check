"""climex-check: Diagnostic benchmarks for extreme heatwave & compound hot-dry analysis."""

from climex_check.pitfalls import (
    area_weighted_mean,
    calendar_expected_days,
    compare_pet_warming_sensitivity,
    compare_tx90p_naive_vs_zhang2005,
    convert_precip_flux_to_mm_per_day,
    generate_ar1_daily_temperature,
    hargreaves_monthly_pet_mm,
    thornthwaite_monthly_pet_mm,
)

__all__ = [
    "area_weighted_mean",
    "calendar_expected_days",
    "compare_pet_warming_sensitivity",
    "compare_tx90p_naive_vs_zhang2005",
    "convert_precip_flux_to_mm_per_day",
    "generate_ar1_daily_temperature",
    "hargreaves_monthly_pet_mm",
    "thornthwaite_monthly_pet_mm",
]
__version__ = "0.1.0"
