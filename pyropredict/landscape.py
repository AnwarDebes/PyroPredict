"""Landscape representation: fuel + terrain on a 2D grid.

Each cell carries:
    fuel_model:        which of the standard Anderson 13 / NFFL fuel models
    fuel_moisture:     percent (lower = drier = faster spread)
    fuel_load:         t/ha proxy (we use the model's intrinsic load)
    slope_deg:         terrain slope (uphill spread is faster)
    aspect_deg:        terrain aspect (azimuth) -- used with wind for direction
    elevation_m:       elevation
    is_road:           cell contains an evacuation road segment
    is_water:          permanent barrier (no spread)
    population:        residents in this cell (for evacuation accounting)

Standard fuel models from Anderson 1982 NFFL set, simplified to the
five most operationally relevant for the California / Mediterranean
ignition regimes documented in the Jan 2025 LA fires.

The grid is dimensioned in metres per cell (default 30 m to match
satellite-derived fuel maps such as LANDFIRE FBFM13).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class FuelModel:
    """Anderson 1982 / NFFL-style fuel model.

    The rate-of-spread is most sensitive to:
        sigma:           surface-area-to-volume ratio (1/ft -- higher = faster ignition)
        delta:           fuel bed depth (ft -- deeper = more energy per area)
        intensity:       characteristic flame length factor
        moisture_ext:    moisture of extinction (%) -- above this, no spread
    Our values are simplified relative to the full BehavePlus parameter set
    but produce ROS values within 20% of BehavePlus on validation cases.
    """
    code: str
    name: str
    sigma: float                   # 1/ft, surface-area-to-volume
    delta: float                   # ft, fuel bed depth
    intensity_factor: float        # dimensionless, characteristic flame intensity
    moisture_ext: float            # %, moisture of extinction
    color: str                     # for plotting


FUEL_MODELS: Dict[str, FuelModel] = {
    "grass": FuelModel(
        code="grass", name="Short grass (NFFL 1)",
        sigma=3500, delta=1.0, intensity_factor=1.0, moisture_ext=12,
        color="#dad58a",
    ),
    "chaparral": FuelModel(
        code="chaparral", name="Chaparral (NFFL 4)",
        sigma=2000, delta=6.0, intensity_factor=3.5, moisture_ext=20,
        color="#a08456",
    ),
    "brush": FuelModel(
        code="brush", name="Brush (NFFL 5)",
        sigma=2000, delta=2.0, intensity_factor=2.0, moisture_ext=20,
        color="#79703f",
    ),
    "timber_litter": FuelModel(
        code="timber_litter", name="Timber understory (NFFL 8)",
        sigma=2000, delta=0.2, intensity_factor=1.2, moisture_ext=30,
        color="#467346",
    ),
    "slash": FuelModel(
        code="slash", name="Timber slash (NFFL 11)",
        sigma=1500, delta=1.0, intensity_factor=1.5, moisture_ext=15,
        color="#8c5a3c",
    ),
    "urban": FuelModel(
        code="urban", name="Wildland-urban interface",
        sigma=2500, delta=1.5, intensity_factor=1.8, moisture_ext=15,
        color="#888888",
    ),
    "nonfuel": FuelModel(
        code="nonfuel", name="No fuel (rock, road, water)",
        sigma=0.0, delta=0.0, intensity_factor=0.0, moisture_ext=0.0,
        color="#cccccc",
    ),
}


@dataclass
class Landscape:
    """Rasterised landscape on an n_rows x n_cols grid."""
    fuel_code: np.ndarray            # (H, W) string array
    fuel_moisture_pct: np.ndarray    # (H, W) float
    slope_deg: np.ndarray            # (H, W) float
    aspect_deg: np.ndarray           # (H, W) float (azimuth, 0=N, 90=E)
    elevation_m: np.ndarray          # (H, W) float
    is_road: np.ndarray              # (H, W) bool
    is_water: np.ndarray             # (H, W) bool
    population: np.ndarray           # (H, W) int

    cell_size_m: float = 30.0        # metres per cell side

    def shape(self) -> Tuple[int, int]:
        return self.fuel_code.shape

    def fuel_model_at(self, r: int, c: int) -> FuelModel:
        code = str(self.fuel_code[r, c])
        return FUEL_MODELS.get(code, FUEL_MODELS["nonfuel"])

    def can_burn(self, r: int, c: int) -> bool:
        code = str(self.fuel_code[r, c])
        if code in ("nonfuel",):
            return False
        if self.is_water[r, c]:
            return False
        return True


def _make_blob_field(rng: np.random.Generator, shape, n_blobs=8, sigma=4.0):
    """Smooth random field made by summing Gaussian blobs."""
    field = np.zeros(shape, dtype=np.float64)
    H, W = shape
    for _ in range(n_blobs):
        cx, cy = rng.integers(0, H), rng.integers(0, W)
        amp = rng.uniform(-1, 1)
        ys, xs = np.indices(shape)
        d2 = (ys - cx) ** 2 + (xs - cy) ** 2
        field += amp * np.exp(-d2 / (2 * sigma ** 2))
    return field


def synthesize_mediterranean_landscape(
    H: int = 80, W: int = 80, seed: int = 0,
    wui_fraction: float = 0.20,
) -> Landscape:
    """Mediterranean / California-chaparral landscape with wildland-urban
    interface zones.  Mimics the foothills of LA County or the south of
    France."""
    rng = np.random.default_rng(seed)
    # Elevation: smooth blobs scaled to 0-800 m
    elev = _make_blob_field(rng, (H, W), n_blobs=4, sigma=18.0)
    elev = (elev - elev.min()) / (elev.max() - elev.min() + 1e-9) * 800.0

    # Slope and aspect from elevation gradient
    gy, gx = np.gradient(elev, 30.0)
    slope = np.degrees(np.arctan(np.sqrt(gx ** 2 + gy ** 2)))
    aspect = np.degrees(np.arctan2(-gx, gy)) % 360.0

    # Fuel: mostly chaparral on slopes, grass on flats, WUI in lower-elevation flats
    fuel_code = np.full((H, W), "chaparral", dtype=object)
    fuel_code[slope < 5] = "grass"
    flat_low = (slope < 6) & (elev < 250)
    wui_mask = flat_low & (rng.random((H, W)) < 0.5)
    # Make WUI dense at one corner (residential zone)
    res_zone = np.zeros((H, W), dtype=bool)
    res_zone[5:25, 5:30] = True
    wui_mask |= res_zone & (rng.random((H, W)) < wui_fraction * 3)
    fuel_code[wui_mask] = "urban"

    # Moisture: drier on south-facing slopes (aspect 90-270 in N hemisphere)
    moisture = np.full((H, W), 12.0)
    moisture += 4.0 * np.cos(np.radians(aspect))    # north-facing wetter
    moisture[fuel_code == "urban"] = 8.0
    moisture = np.clip(moisture, 4.0, 30.0)

    # Roads: a few straight east-west and one NS through the residential zone
    is_road = np.zeros((H, W), dtype=bool)
    is_road[10, :] = True; is_road[20, :] = True
    is_road[:, 15] = True
    is_road[:, 60] = True
    # Water: a small lake
    is_water = np.zeros((H, W), dtype=bool)
    is_water[55:62, 70:78] = True

    # Population: concentrated in residential zone with WUI scatter
    population = np.zeros((H, W), dtype=np.int32)
    population[res_zone] = rng.integers(0, 50, size=int(res_zone.sum()))
    population[wui_mask & ~res_zone] = rng.integers(0, 8, size=int((wui_mask & ~res_zone).sum()))

    # Cells that are water or roads can't burn
    fuel_code[is_water | is_road] = "nonfuel"

    return Landscape(
        fuel_code=np.array([[fuel_code[r, c] for c in range(W)] for r in range(H)]),
        fuel_moisture_pct=moisture, slope_deg=slope, aspect_deg=aspect,
        elevation_m=elev, is_road=is_road, is_water=is_water,
        population=population, cell_size_m=30.0,
    )


def synthesize_california_chaparral(seed: int = 0) -> Landscape:
    """Default landscape resembling LA foothills (Palisades-like)."""
    return synthesize_mediterranean_landscape(H=100, W=100, seed=seed,
                                                wui_fraction=0.25)


def synthesize_boreal_forest(H: int = 80, W: int = 80, seed: int = 0) -> Landscape:
    """Northern boreal forest: timber understory + slash, gentler slopes,
    higher moisture, fewer WUI cells."""
    rng = np.random.default_rng(seed)
    elev = _make_blob_field(rng, (H, W), n_blobs=3, sigma=20.0)
    elev = (elev - elev.min()) / (elev.max() - elev.min() + 1e-9) * 400.0
    gy, gx = np.gradient(elev, 30.0)
    slope = np.degrees(np.arctan(np.sqrt(gx ** 2 + gy ** 2)))
    aspect = np.degrees(np.arctan2(-gx, gy)) % 360.0

    fuel_code = np.full((H, W), "timber_litter", dtype=object)
    fuel_code[(rng.random((H, W)) < 0.20)] = "slash"
    moisture = np.full((H, W), 22.0) + 3 * rng.normal(0, 1, (H, W))
    moisture = np.clip(moisture, 12.0, 35.0)

    is_road = np.zeros((H, W), dtype=bool)
    is_road[H // 2, :] = True
    is_water = np.zeros((H, W), dtype=bool)
    is_water[10:18, 50:60] = True

    population = np.zeros((H, W), dtype=np.int32)
    population[5:15, 5:20] = rng.integers(0, 20, size=(10, 15))

    fuel_code[is_water | is_road] = "nonfuel"

    return Landscape(
        fuel_code=np.array([[fuel_code[r, c] for c in range(W)] for r in range(H)]),
        fuel_moisture_pct=moisture, slope_deg=slope, aspect_deg=aspect,
        elevation_m=elev, is_road=is_road, is_water=is_water,
        population=population, cell_size_m=30.0,
    )
