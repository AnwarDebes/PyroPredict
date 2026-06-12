"""Cellular automaton wildfire spread with Rothermel rate-of-spread.

We model the burning state of each cell as one of:
    UNBURNT = 0 (combustible, not yet ignited)
    IGNITED = 1 (currently burning)
    BURNT   = 2 (consumed, no longer spreading)
    UNBURNABLE = 3 (water, road, nonfuel)

At every timestep dt (typically 10-30 minutes), an ignited cell tries
to propagate to its 8 neighbours.  The propagation probability is

    P(ignite) = 1 - exp(-ROS(dir_neighbour) * dt / cell_distance)

where ROS is the directional rate of spread computed from the
Rothermel 1972 equation simplified for operational use:

    R0 = I_R * xi / (rho_b * eps * Q)               (base)
    R(theta) = R0 * (1 + phi_w + phi_s)             (effective)

with corrections phi_w (wind) and phi_s (slope) standard.  We
parameterise the surface intensity I_R from fuel_model.intensity_factor
and modulate by dryness 1 - moisture/moisture_ext.  Wind correction
phi_w peaks when wind blows toward the neighbour; slope phi_s adds
when slope direction matches the propagation direction.

Reference units: ROS in m/min (operational); cell distance in m.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .landscape import Landscape, FUEL_MODELS, FuelModel
from .weather import WeatherSeries


UNBURNT = 0
IGNITED = 1
BURNT = 2
UNBURNABLE = 3


# 8-neighbour offsets and bearing directions
NEIGHBOURS = [
    (-1, 0, 0.0),     # N
    (-1, 1, 45.0),    # NE
    (0, 1, 90.0),     # E
    (1, 1, 135.0),    # SE
    (1, 0, 180.0),    # S
    (1, -1, 225.0),   # SW
    (0, -1, 270.0),   # W
    (-1, -1, 315.0),  # NW
]


def rothermel_rate_of_spread(
    fm: FuelModel, moisture_pct: float,
    wind_speed_kmh: float, wind_from_deg: float,
    direction_deg: float, slope_deg: float, slope_aspect_deg: float,
) -> float:
    """Simplified Rothermel ROS in m/min for a single cell in a given
    propagation direction.

    Parameters
    ----------
    fm : FuelModel
        The fuel's properties.
    moisture_pct : float
        Live + dead average fuel moisture content [%]
    wind_speed_kmh : float
        Wind speed at midflame height (we use surface speed here).
    wind_from_deg : float
        Meteorological wind FROM direction (0=N).
    direction_deg : float
        Direction of propagation (0=N, 90=E).
    slope_deg : float
        Local slope.
    slope_aspect_deg : float
        Azimuth that the slope FACES (uphill direction).
    """
    if fm.code == "nonfuel" or fm.sigma <= 0:
        return 0.0
    if moisture_pct >= fm.moisture_ext:
        return 0.0

    # Dryness factor
    dryness = (1.0 - moisture_pct / fm.moisture_ext)
    dryness = max(0.0, dryness)

    # Base ROS scaling (m/min): empirical with intensity factor.  Calibrated
    # so that chaparral under Santa Ana wind (~60-80 km/h, 10% moisture)
    # produces 100-300 m/min spread rates matching documented behaviour
    # (e.g., Palisades Fire Jan 2025 grew ~1000 ha/h).
    base = fm.intensity_factor * dryness * np.sqrt(fm.sigma / 1500.0) * np.sqrt(max(0.2, fm.delta))
    R0 = 1.2 * base                       # 1.5-9 m/min base for chaparral

    # Wind direction: convert "from" to "toward"
    wind_toward = (wind_from_deg + 180.0) % 360.0
    angle_to_neighbour = (direction_deg - wind_toward + 540.0) % 360.0 - 180.0
    wind_align = max(0.0, np.cos(np.radians(angle_to_neighbour)))
    phi_w = 0.0
    if wind_speed_kmh > 0:
        # Convert km/h to m/s for the wind factor
        u_ms = wind_speed_kmh / 3.6
        phi_w = 7.0 * (u_ms / 5.0) ** 1.5 * wind_align ** 2

    # Slope: uphill bonus when propagation direction matches aspect
    angle_to_slope = (direction_deg - slope_aspect_deg + 540.0) % 360.0 - 180.0
    slope_align = max(0.0, np.cos(np.radians(angle_to_slope)))
    phi_s = 0.0
    if slope_deg > 0:
        phi_s = 5.275 * (slope_deg / 100.0) ** 2 * slope_align

    return R0 * (1.0 + phi_w + phi_s)


@dataclass
class SpreadState:
    """Mutable spread state at a given simulation time."""
    state: np.ndarray                  # (H, W) int8 UNBURNT/IGNITED/BURNT/UNBURNABLE
    ignition_time: np.ndarray          # (H, W) float -- hours since simulation start
    intensity: np.ndarray              # (H, W) float -- ROS at ignition time


class CellularAutomatonSpread:
    """8-neighbour Rothermel CA simulator."""

    def __init__(self, landscape: Landscape):
        self.land = landscape

    def init_state(self, ignition_cells: List[Tuple[int, int]]) -> SpreadState:
        H, W = self.land.shape()
        state = np.zeros((H, W), dtype=np.int8)
        # Mark unburnable
        for r in range(H):
            for c in range(W):
                if not self.land.can_burn(r, c):
                    state[r, c] = UNBURNABLE
        # Ignite
        for (r, c) in ignition_cells:
            if state[r, c] != UNBURNABLE:
                state[r, c] = IGNITED
        ig_time = np.full((H, W), -1.0, dtype=np.float64)
        for (r, c) in ignition_cells:
            ig_time[r, c] = 0.0
        intensity = np.zeros((H, W), dtype=np.float64)
        return SpreadState(state=state, ignition_time=ig_time, intensity=intensity)

    def step(self, ss: SpreadState, weather_hour: WeatherSeries, hour_idx: int,
              dt_min: float, rng: np.random.Generator,
              residence_time_min: float = 30.0) -> None:
        """Advance one CA step in place."""
        H, W = self.land.shape()
        ws = float(weather_hour.wind_speed_kmh[hour_idx])
        wd = float(weather_hour.wind_dir_deg[hour_idx])
        # Propagation from IGNITED cells
        ignited = np.argwhere(ss.state == IGNITED)
        for (r, c) in ignited:
            fm_here = self.land.fuel_model_at(r, c)
            moist_here = float(self.land.fuel_moisture_pct[r, c])
            slope_here = float(self.land.slope_deg[r, c])
            aspect_here = float(self.land.aspect_deg[r, c])
            for (dr, dc, theta) in NEIGHBOURS:
                rn, cn = int(r) + dr, int(c) + dc
                if rn < 0 or rn >= H or cn < 0 or cn >= W:
                    continue
                if ss.state[rn, cn] != UNBURNT:
                    continue
                fm_n = self.land.fuel_model_at(rn, cn)
                moist_n = float(self.land.fuel_moisture_pct[rn, cn])
                # Distance to neighbour: cell_size for cardinal, sqrt(2) for diagonal
                dist = self.land.cell_size_m * (np.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)
                # Compute ROS in propagation direction
                ros = rothermel_rate_of_spread(
                    fm=fm_n, moisture_pct=moist_n,
                    wind_speed_kmh=ws, wind_from_deg=wd,
                    direction_deg=theta,
                    slope_deg=slope_here, slope_aspect_deg=aspect_here,
                )
                if ros <= 0:
                    continue
                # P(ignite within dt_min)
                t_min = dist / max(ros, 1e-6)
                p = 1.0 - np.exp(-dt_min / max(t_min, 1e-6))
                if rng.random() < p:
                    ss.state[rn, cn] = IGNITED
                    ss.ignition_time[rn, cn] = hour_idx + (dt_min / 60.0)
                    ss.intensity[rn, cn] = ros
        # Burn out cells that have been burning for residence_time_min
        for (r, c) in np.argwhere(ss.state == IGNITED):
            current_min = (hour_idx + dt_min / 60.0) * 60.0
            ig_min = ss.ignition_time[r, c] * 60.0 if ss.ignition_time[r, c] >= 0 else 0.0
            if (current_min - ig_min) >= residence_time_min:
                ss.state[r, c] = BURNT

    def simulate(
        self,
        ignition_cells: List[Tuple[int, int]],
        weather: WeatherSeries,
        n_hours: int = 12, dt_min: float = 15.0,
        seed: int = 0,
    ) -> SpreadState:
        rng = np.random.default_rng(seed)
        ss = self.init_state(ignition_cells)
        steps_per_hour = int(60.0 / dt_min)
        for hour_idx in range(n_hours):
            for _ in range(steps_per_hour):
                self.step(ss, weather, hour_idx, dt_min, rng)
        return ss
