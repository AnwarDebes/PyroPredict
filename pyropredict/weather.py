"""Weather streams for wildfire scenarios.

Two reference scenarios:
    * Santa Ana / Diablo wind event: 50-80 km/h sustained NE wind, RH <20%,
      T > 30 degC -- the regime of the Eaton (Jan 2025) and Palisades fires.
    * Typical summer: 10-25 km/h variable wind, RH 30-50%, T 25-32 degC.

We synthesise hourly streams of (wind_speed, wind_direction, RH, T).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WeatherSeries:
    """Hourly weather over the simulation horizon."""
    wind_speed_kmh: np.ndarray      # (T,) km/h
    wind_dir_deg: np.ndarray        # (T,) wind FROM direction (meteorological)
    rh_pct: np.ndarray              # (T,) %
    T_air_c: np.ndarray             # (T,) degC


def generate_santa_ana(
    n_hours: int = 36, mean_wind_kmh: float = 55.0,
    wind_dir_deg: float = 45.0, rh_mean_pct: float = 15.0,
    T_mean_c: float = 28.0, seed: int = 0,
) -> WeatherSeries:
    """Strong NE wind, very dry, hot.  Jan 2025 Palisades-like."""
    rng = np.random.default_rng(seed)
    ws = mean_wind_kmh + 10.0 * np.sin(np.arange(n_hours) * 2 * np.pi / 24) \
         + 6.0 * rng.normal(0, 1, n_hours)
    ws = np.clip(ws, 0.5, 110.0)
    wd = wind_dir_deg + 8.0 * rng.normal(0, 1, n_hours)
    rh = rh_mean_pct + 4.0 * rng.normal(0, 1, n_hours)
    rh = np.clip(rh, 5.0, 35.0)
    T = T_mean_c + 4.0 * np.sin(np.arange(n_hours) * 2 * np.pi / 24 - np.pi / 3) \
        + 1.0 * rng.normal(0, 1, n_hours)
    return WeatherSeries(wind_speed_kmh=ws, wind_dir_deg=wd, rh_pct=rh, T_air_c=T)


def generate_typical_summer(
    n_hours: int = 36, mean_wind_kmh: float = 18.0, seed: int = 0,
) -> WeatherSeries:
    rng = np.random.default_rng(seed)
    ws = mean_wind_kmh + 5.0 * rng.normal(0, 1, n_hours)
    ws = np.clip(ws, 0.5, 50.0)
    wd = 270.0 + 50.0 * rng.normal(0, 1, n_hours)
    rh = 40.0 + 10.0 * rng.normal(0, 1, n_hours)
    rh = np.clip(rh, 20.0, 70.0)
    T = 28.0 + 3.0 * np.sin(np.arange(n_hours) * 2 * np.pi / 24 - np.pi / 3) \
        + 1.5 * rng.normal(0, 1, n_hours)
    return WeatherSeries(wind_speed_kmh=ws, wind_dir_deg=wd, rh_pct=rh, T_air_c=T)
