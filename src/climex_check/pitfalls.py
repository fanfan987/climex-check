"""Core diagnostic functions reproducing common silent bugs in extreme climate research.

Each function is intentionally lightweight (pure NumPy) so researchers can run
reproducible diagnostics in seconds without complex geospatial binary dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class TX90pComparison:
    """Comparison of naive vs. Zhang et al. (2005) bootstrapped TX90p exceedance rates (%)."""

    naive_annual_pct: np.ndarray
    zhang2005_annual_pct: np.ndarray
    naive_in_base_mean: float
    naive_out_base_mean: float
    zhang_in_base_mean: float
    zhang_out_base_mean: float

    @property
    def naive_step_jump_pct(self) -> float:
        """Artificial step-jump (out-of-base minus in-base, percentage points)."""
        return self.naive_out_base_mean - self.naive_in_base_mean

    @property
    def zhang_step_jump_pct(self) -> float:
        """Residual difference after Zhang (2005) leave-one-out bootstrap."""
        return self.zhang_out_base_mean - self.zhang_in_base_mean


def _windowed_samples(base_data: np.ndarray, window: int) -> np.ndarray:
    """Build circular calendar-day windows with shape (n_days, n_base * window)."""
    if window % 2 != 1 or window < 1:
        raise ValueError("window must be a positive odd integer (e.g., 5).")
    n_base, n_days = base_data.shape
    half = window // 2
    padded = np.concatenate([base_data[:, -half:], base_data, base_data[:, :half]], axis=1) if half > 0 else base_data
    # Shape: (n_base, n_days, window) -> (n_days, n_base * window)
    slices = [padded[:, i : i + n_days] for i in range(window)]
    stacked = np.stack(slices, axis=-1)
    return stacked.transpose(1, 0, 2).reshape(n_days, n_base * window)


def generate_ar1_daily_temperature(
    n_years: int = 60,
    n_days: int = 365,
    rho: float = 0.8,
    mean_c: float = 25.0,
    std_c: float = 4.5,
    seed: int = 42,
) -> np.ndarray:
    """Generate a stationary synoptic-scale AR(1) daily temperature array (n_years, n_days).

    Real daily maximum temperatures have strong day-to-day persistence (rho ~ 0.75-0.85),
    which reduces effective degrees of freedom in 5-day percentile windows and makes the
    Zhang et al. (2005) base-period step-jump clearly visible (~0.8-1.0 percentage points).
    """
    rng = np.random.default_rng(seed)
    burn_in = 100
    total = n_years * n_days + burn_in
    eps = rng.normal(0.0, 1.0, size=total)
    x = np.empty(total, dtype=float)
    x[0] = eps[0]
    scale = math.sqrt(max(0.0, 1.0 - rho**2))
    for i in range(1, total):
        x[i] = rho * x[i - 1] + scale * eps[i]
    return mean_c + std_c * x[burn_in:].reshape(n_years, n_days)


def compare_tx90p_naive_vs_zhang2005(
    daily_tasmax: np.ndarray,
    base_years: int = 30,
    q: float = 90.0,
    window: int = 5,
    quantile_method: str = "median_unbiased",
) -> TX90pComparison:
    """Compare naive in-sample percentile TX90p against Zhang et al. (2005) bootstrap.

    Parameters
    ----------
    daily_tasmax : np.ndarray
        2D array of daily maximum temperatures with shape ``(n_years, n_days)``.
    base_years : int, default 30
        Number of initial years defining the climatological base period.
    q : float, default 90.0
        Percentile threshold (e.g., 90.0 for TX90p).
    window : int, default 5
        Centered moving calendar-day window size (Zhang et al., 2005 uses 5 days).

    Returns
    -------
    TX90pComparison
        Annual exceedance percentages and base-boundary step-jump diagnostics.
    """
    arr = np.asarray(daily_tasmax, dtype=float)
    if arr.ndim != 2:
        raise ValueError("daily_tasmax must be a 2D array of shape (n_years, n_days).")
    n_years, n_days = arr.shape
    if not (2 <= base_years < n_years):
        raise ValueError("base_years must be >= 2 and strictly less than n_years.")

    base = arr[:base_years]
    base_win = _windowed_samples(base, window=window)
    # Hyndman-Fan type-8 (median_unbiased) is the standard estimator recommended by
    # Hyndman & Fan (1996) and used in xclim / ETCCDI percentile indices.
    thresh_full = np.percentile(base_win, q=q, axis=1, method=quantile_method)

    naive_pct = 100.0 * np.mean(arr > thresh_full[None, :], axis=1)

    # Zhang et al. (2005) leave-one-out replacement bootstrap for in-base years:
    # For each in-base year y, form (base_years - 1) bootstrap base sets by replacing
    # year y with each other year k != y, then average the resulting exceedance rates.
    zhang_pct = naive_pct.copy()
    half = window // 2
    padded_base = (
        np.concatenate([base[:, -half:], base, base[:, :half]], axis=1)
        if half > 0
        else base
    )
    # per_year_win shape: (base_years, n_days, window)
    per_year_win = np.stack(
        [padded_base[:, i : i + n_days] for i in range(window)], axis=-1
    )

    all_idx = np.arange(base_years)
    for y in range(base_years):
        others = all_idx[all_idx != y]
        rates = np.empty(len(others), dtype=float)
        # Pre-extract the (base_years - 1) years excluding y
        base_minus_y = per_year_win[others]  # (base_years - 1, n_days, window)
        for idx_pos, k in enumerate(others):
            # Replace year y with a duplicate of year k
            boot_block = np.concatenate(
                [base_minus_y, per_year_win[k : k + 1]], axis=0
            )
            boot_samples = boot_block.transpose(1, 0, 2).reshape(n_days, base_years * window)
            thresh_boot = np.percentile(boot_samples, q=q, axis=1, method=quantile_method)
            rates[idx_pos] = 100.0 * np.mean(arr[y] > thresh_boot)
        zhang_pct[y] = float(np.mean(rates))

    return TX90pComparison(
        naive_annual_pct=naive_pct,
        zhang2005_annual_pct=zhang_pct,
        naive_in_base_mean=float(np.mean(naive_pct[:base_years])),
        naive_out_base_mean=float(np.mean(naive_pct[base_years:])),
        zhang_in_base_mean=float(np.mean(zhang_pct[:base_years])),
        zhang_out_base_mean=float(np.mean(zhang_pct[base_years:])),
    )


_MONTH_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)
_MONTH_MID_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)


def _extraterrestrial_radiation_mm_day(lat_deg: float) -> np.ndarray:
    """FAO-56 monthly mean extraterrestrial radiation converted to equivalent mm/day."""
    phi = math.radians(lat_deg)
    g_sc = 0.0820  # MJ m-2 min-1
    ra_mj = np.empty(12, dtype=float)
    for m, j in enumerate(_MONTH_MID_DOY):
        dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * j / 365.0)
        delta = 0.409 * math.sin(2.0 * math.pi * j / 365.0 - 1.39)
        arg = max(-1.0, min(1.0, -math.tan(phi) * math.tan(delta)))
        ws = math.acos(arg)
        ra = (
            (24.0 * 60.0 / math.pi)
            * g_sc
            * dr
            * (ws * math.sin(phi) * math.sin(delta) + math.cos(phi) * math.cos(delta) * math.sin(ws))
        )
        ra_mj[m] = max(0.0, ra)
    # 1 MJ m-2 day-1 == 0.408 mm day-1 of water evaporation
    return 0.408 * ra_mj


def _daylight_hours(lat_deg: float) -> np.ndarray:
    """Approximate monthly mean daylight hours for Thornthwaite correction factor."""
    phi = math.radians(lat_deg)
    hours = np.empty(12, dtype=float)
    for m, j in enumerate(_MONTH_MID_DOY):
        delta = 0.409 * math.sin(2.0 * math.pi * j / 365.0 - 1.39)
        arg = max(-1.0, min(1.0, -math.tan(phi) * math.tan(delta)))
        ws = math.acos(arg)
        hours[m] = (24.0 / math.pi) * ws
    return hours


def thornthwaite_monthly_pet_mm(tmean_c: np.ndarray, lat_deg: float = 35.0) -> np.ndarray:
    """Compute monthly PET (mm/month) via Thornthwaite (1948) for a 12-month climatology."""
    t = np.asarray(tmean_c, dtype=float)
    if t.shape != (12,):
        raise ValueError("tmean_c must have shape (12,) for 12 calendar months.")
    t_pos = np.maximum(t, 0.0)
    heat_index = float(np.sum((t_pos / 5.0) ** 1.514))
    if heat_index <= 0.0:
        return np.zeros(12, dtype=float)
    a = (
        6.75e-7 * heat_index**3
        - 7.71e-5 * heat_index**2
        + 1.792e-2 * heat_index
        + 0.49239
    )
    unadjusted = np.where(t_pos > 0.0, 16.0 * ((10.0 * t_pos / heat_index) ** a), 0.0)
    k = (_daylight_hours(lat_deg) / 12.0) * (_MONTH_DAYS / 30.0)
    return unadjusted * k


def hargreaves_monthly_pet_mm(
    tmean_c: np.ndarray,
    tmin_c: np.ndarray,
    tmax_c: np.ndarray,
    lat_deg: float = 35.0,
) -> np.ndarray:
    """Compute monthly PET (mm/month) via radiation-constrained Hargreaves-Samani (1985)."""
    tmean = np.asarray(tmean_c, dtype=float)
    tmin = np.asarray(tmin_c, dtype=float)
    tmax = np.asarray(tmax_c, dtype=float)
    if not (tmean.shape == tmin.shape == tmax.shape == (12,)):
        raise ValueError("tmean_c, tmin_c, tmax_c must each have shape (12,).")
    dtr = np.maximum(tmax - tmin, 0.0)
    ra_mm = _extraterrestrial_radiation_mm_day(lat_deg)
    pet_day = np.maximum(0.0, 0.0023 * ra_mm * (tmean + 17.8) * np.sqrt(dtr))
    return pet_day * _MONTH_DAYS


def compare_pet_warming_sensitivity(
    tmean_c: np.ndarray,
    tmin_c: np.ndarray,
    tmax_c: np.ndarray,
    lat_deg: float = 35.0,
    warming_delta_c: float = 2.0,
) -> dict[str, float]:
    """Compare annual PET percentage increase under uniform warming: Thornthwaite vs. Hargreaves.

    Demonstrates the Sheffield et al. (2012) warning that temperature-only Thornthwaite PET
    responds much more aggressively to warming than radiation-constrained PET.
    """
    th_base = float(np.sum(thornthwaite_monthly_pet_mm(tmean_c, lat_deg=lat_deg)))
    th_warm = float(np.sum(thornthwaite_monthly_pet_mm(np.asarray(tmean_c) + warming_delta_c, lat_deg=lat_deg)))

    hg_base = float(np.sum(hargreaves_monthly_pet_mm(tmean_c, tmin_c, tmax_c, lat_deg=lat_deg)))
    hg_warm = float(
        np.sum(
            hargreaves_monthly_pet_mm(
                np.asarray(tmean_c) + warming_delta_c,
                np.asarray(tmin_c) + warming_delta_c,
                np.asarray(tmax_c) + warming_delta_c,
                lat_deg=lat_deg,
            )
        )
    )
    th_pct = 100.0 * (th_warm - th_base) / th_base
    hg_pct = 100.0 * (hg_warm - hg_base) / hg_base
    return {
        "thornthwaite_base_mm": th_base,
        "thornthwaite_warm_mm": th_warm,
        "thornthwaite_increase_pct": th_pct,
        "hargreaves_base_mm": hg_base,
        "hargreaves_warm_mm": hg_warm,
        "hargreaves_increase_pct": hg_pct,
        "overestimation_ratio": th_pct / hg_pct if hg_pct > 0 else float("inf"),
    }


def area_weighted_mean(field_lat_lon: np.ndarray, lat_deg: np.ndarray) -> tuple[float, float]:
    """Return (unweighted_mean, cos_lat_weighted_mean) for a 2D (lat, lon) field."""
    field = np.asarray(field_lat_lon, dtype=float)
    lat = np.asarray(lat_deg, dtype=float)
    if field.ndim != 2 or field.shape[0] != lat.shape[0]:
        raise ValueError("field_lat_lon must have shape (n_lat, n_lon) matching lat_deg.")
    weights = np.cos(np.deg2rad(lat))
    if np.any(weights < -1e-12):
        raise ValueError("lat_deg must lie within [-90, 90].")
    weights = np.maximum(weights, 0.0)[:, None] * np.ones((1, field.shape[1]))
    valid = np.isfinite(field)
    unweighted = float(np.nanmean(field))
    weighted = float(np.sum(field[valid] * weights[valid]) / np.sum(weights[valid]))
    return unweighted, weighted


def calendar_expected_days(calendar: str, year: int) -> int:
    """Return expected day count in a year for standard, noleap, or 360_day CMIP6 calendars."""
    cal = calendar.strip().lower()
    if cal in {"standard", "gregorian", "proleptic_gregorian"}:
        is_leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
        return 366 if is_leap else 365
    if cal in {"noleap", "365_day"}:
        return 365
    if cal == "360_day":
        return 360
    raise ValueError(f"Unsupported calendar: {calendar!r}")


def convert_precip_flux_to_mm_per_day(pr_kg_m2_s: np.ndarray | float) -> np.ndarray:
    """Convert CMIP6/ERA5 precipitation flux (kg m-2 s-1) to mm/day (× 86400)."""
    return np.asarray(pr_kg_m2_s, dtype=float) * 86400.0
