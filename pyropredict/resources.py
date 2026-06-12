"""Resource deployment optimisation: place K fire crews to maximise
expected protected population.

Each crew, when stationed at cell c, reduces the ignition probability
of cells within a containment radius (e.g., 6 cells / 180 m) by a fixed
factor (e.g., 0.5).  Given a forecast spread state and a populated grid,
we want to choose K crew locations that minimise expected population
loss.

We use greedy submodular maximisation (1 - 1/e approximation guarantee)
over candidate cells that are themselves NOT on fire / unburnable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Set, Tuple

import numpy as np

from .landscape import Landscape
from .spread import SpreadState, IGNITED, BURNT, UNBURNABLE


@dataclass
class CrewConfig:
    containment_radius_cells: int = 5
    suppression_factor: float = 0.5         # ignition prob multiplied by this
    max_candidates_per_axis: int = 30        # downsample candidate grid


def expected_population_loss(
    landscape: Landscape, spread: SpreadState,
    crew_locations: Optional[List[Tuple[int, int]]] = None,
    cfg: Optional[CrewConfig] = None,
) -> float:
    """Sum of population in cells with state IGNITED or BURNT, where
    crew-protected cells have their fire-state probabilistically reduced
    (we simply zero-out IGNITED/BURNT contribution within radius for
    a deterministic upper-bound)."""
    if cfg is None:
        cfg = CrewConfig()
    H, W = landscape.shape()
    burning = (spread.state == IGNITED) | (spread.state == BURNT)
    if crew_locations:
        protected = np.zeros((H, W), dtype=bool)
        for (r, c) in crew_locations:
            r0, r1 = max(0, r - cfg.containment_radius_cells), min(H, r + cfg.containment_radius_cells + 1)
            c0, c1 = max(0, c - cfg.containment_radius_cells), min(W, c + cfg.containment_radius_cells + 1)
            protected[r0:r1, c0:c1] = True
        # Within protected region, ``suppression_factor`` of the population is saved.
        loss = float(np.sum(landscape.population[burning & ~protected])) + \
               float(np.sum(landscape.population[burning & protected]) * cfg.suppression_factor)
    else:
        loss = float(np.sum(landscape.population[burning]))
    return loss


def optimal_crew_placement(
    landscape: Landscape, forecast: SpreadState,
    n_crews: int = 5, cfg: Optional[CrewConfig] = None,
) -> dict:
    """Greedy submodular placement.

    At each iteration, evaluate the marginal loss reduction for placing
    a new crew at each candidate cell (downsampled grid), and pick the
    cell with the largest marginal reduction.  O(n_crews * n_candidates).
    """
    if cfg is None:
        cfg = CrewConfig()
    H, W = landscape.shape()
    step = max(1, max(H, W) // cfg.max_candidates_per_axis)
    candidates: List[Tuple[int, int]] = []
    for r in range(0, H, step):
        for c in range(0, W, step):
            if landscape.is_water[r, c]:
                continue
            # Candidate must be currently unburnt (crews can't deploy into fire)
            if forecast.state[r, c] in (IGNITED, BURNT):
                continue
            candidates.append((r, c))

    placed: List[Tuple[int, int]] = []
    base_loss = expected_population_loss(landscape, forecast, None, cfg)
    history = [{"step": 0, "loss": base_loss, "marginal_gain": 0.0,
                 "placed": []}]
    for k in range(n_crews):
        best_cand = None; best_loss = float("inf")
        for cand in candidates:
            if cand in placed:
                continue
            loss = expected_population_loss(
                landscape, forecast, placed + [cand], cfg,
            )
            if loss < best_loss:
                best_loss = loss; best_cand = cand
        if best_cand is None:
            break
        placed.append(best_cand)
        marginal = history[-1]["loss"] - best_loss
        history.append({"step": k + 1, "loss": best_loss,
                         "marginal_gain": float(marginal),
                         "placed": list(placed)})
    final_loss = history[-1]["loss"]
    return {
        "placed_crews": placed,
        "initial_loss": base_loss,
        "final_loss": final_loss,
        "population_saved": float(base_loss - final_loss),
        "history": history,
    }
