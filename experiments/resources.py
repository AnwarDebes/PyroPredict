"""Resource deployment optimisation experiment.

For a fixed budget of K fire crews, we compare:

    * random placement (baseline)
    * forecast-blind placement (place crews on highest-value cells
      WITHOUT looking at the spread forecast -- e.g., near the most
      populated structures)
    * forecast-aware greedy placement (PyroPredict: place crews on
      cells where their containment radius would intersect the
      forecast spread path, maximising expected population protected)

We report total expected population loss (with vs without crews) across
multiple spread scenarios and crew budgets K in {1, 3, 5, 10}.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from pyropredict import (
    synthesize_california_chaparral, generate_santa_ana,
    CellularAutomatonSpread, optimal_crew_placement, IGNITED, BURNT,
)
from pyropredict.resources import (
    CrewConfig, expected_population_loss,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def _find_burnable_ignition(land, target_r, target_c):
    H, W = land.shape()
    best = None; best_d = 1e9
    for r in range(H):
        for c in range(W):
            if land.can_burn(r, c):
                d = (r - target_r) ** 2 + (c - target_c) ** 2
                if d < best_d:
                    best_d = d; best = (r, c)
    return best


def population_greedy_placement(land, forecast, n_crews: int,
                                  cfg: CrewConfig) -> dict:
    """Forecast-BLIND baseline: place crews on cells with high local
    population density, ignoring where the fire is going."""
    H, W = land.shape()
    step = max(1, max(H, W) // cfg.max_candidates_per_axis)
    candidates = []
    rad = cfg.containment_radius_cells
    for r in range(0, H, step):
        for c in range(0, W, step):
            if land.is_water[r, c]: continue
            if forecast.state[r, c] in (IGNITED, BURNT): continue
            r0, r1 = max(0, r - rad), min(H, r + rad + 1)
            c0, c1 = max(0, c - rad), min(W, c + rad + 1)
            local_pop = int(land.population[r0:r1, c0:c1].sum())
            candidates.append(((r, c), local_pop))
    candidates.sort(key=lambda x: -x[1])
    placed = []
    history = []
    base_loss = expected_population_loss(land, forecast, None, cfg)
    history.append({"step": 0, "loss": base_loss})
    for k in range(n_crews):
        if not candidates: break
        cand, _ = candidates[k]
        placed.append(cand)
        loss = expected_population_loss(land, forecast, placed, cfg)
        history.append({"step": k + 1, "loss": loss, "placed": list(placed)})
    return {"placed_crews": placed,
            "initial_loss": base_loss,
            "final_loss": history[-1]["loss"],
            "population_saved": base_loss - history[-1]["loss"],
            "history": history}


def random_placement(land, forecast, n_crews: int, cfg: CrewConfig,
                       seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    H, W = land.shape()
    step = max(1, max(H, W) // cfg.max_candidates_per_axis)
    candidates = []
    for r in range(0, H, step):
        for c in range(0, W, step):
            if land.is_water[r, c]: continue
            if forecast.state[r, c] in (IGNITED, BURNT): continue
            candidates.append((r, c))
    rng.shuffle(candidates)
    placed = candidates[:n_crews]
    base = expected_population_loss(land, forecast, None, cfg)
    final = expected_population_loss(land, forecast, placed, cfg)
    return {"placed_crews": placed, "initial_loss": base,
             "final_loss": final, "population_saved": base - final}


def run_scenario(seed: int, mean_wind_kmh: float = 80.0,
                  n_hours: int = 6, dt_min: float = 15.0,
                  crew_budgets=(1, 3, 5, 10)) -> dict:
    land = synthesize_california_chaparral(seed=seed)
    ign = _find_burnable_ignition(land, target_r=5, target_c=40)
    weather = generate_santa_ana(n_hours=n_hours, mean_wind_kmh=mean_wind_kmh,
                                   wind_dir_deg=45.0, seed=seed)
    ca = CellularAutomatonSpread(land)
    forecast = ca.simulate([ign], weather, n_hours=4, dt_min=dt_min, seed=seed)
    cfg = CrewConfig(containment_radius_cells=5)
    rows = []
    for K in crew_budgets:
        random_res = random_placement(land, forecast, K, cfg, seed=seed)
        popblind_res = population_greedy_placement(land, forecast, K, cfg)
        aware_res = optimal_crew_placement(land, forecast, n_crews=K, cfg=cfg)
        rows.append({
            "n_crews": K,
            "random": {"population_saved": random_res["population_saved"]},
            "pop_greedy": {"population_saved": popblind_res["population_saved"]},
            "aware_greedy": {"population_saved": aware_res["population_saved"]},
            "baseline_loss": random_res["initial_loss"],
        })
    return {"seed": seed, "mean_wind_kmh": mean_wind_kmh,
             "results_by_budget": rows}


def main(out_path: Path = RESULTS_DIR / "resources.json",
         seeds=(0, 1, 2), winds=(65.0, 80.0)):
    rows = []
    overall = time.time()
    for wind in winds:
        for seed in seeds:
            r = run_scenario(seed=seed, mean_wind_kmh=wind)
            rows.append(r)
            for budget_row in r["results_by_budget"]:
                K = budget_row["n_crews"]
                base = budget_row["baseline_loss"]
                rand = budget_row["random"]["population_saved"]
                blind = budget_row["pop_greedy"]["population_saved"]
                aware = budget_row["aware_greedy"]["population_saved"]
                print(f"  wind={wind:4.1f} seed={seed} K={K:2d}: "
                      f"baseline_loss={base:.0f}  "
                      f"saved random={rand:.0f}  pop_greedy={blind:.0f}  "
                      f"aware_greedy={aware:.0f}")
    print(f"\nTotal: {time.time() - overall:.1f}s")

    # Aggregate
    summary = {}
    for wind in winds:
        for K in (1, 3, 5, 10):
            rel = []
            for r in rows:
                if r["mean_wind_kmh"] != wind: continue
                for bk in r["results_by_budget"]:
                    if bk["n_crews"] == K:
                        rel.append(bk)
            if not rel: continue
            for tag in ("random", "pop_greedy", "aware_greedy"):
                vals = np.array([b[tag]["population_saved"] for b in rel])
                summary[f"wind_{wind}/K={K}/{tag}"] = {
                    "mean": float(vals.mean()),
                    "std":  float(vals.std()),
                }
            baseline_means = np.array([b["baseline_loss"] for b in rel])
            summary[f"wind_{wind}/K={K}/baseline_loss"] = float(baseline_means.mean())

    print("\n=== Summary (residents saved by crew placement) ===")
    for wind in winds:
        print(f"  wind={wind:4.1f} km/h:")
        for K in (1, 3, 5, 10):
            line = f"    K={K:2d} (baseline_loss={summary[f'wind_{wind}/K={K}/baseline_loss']:.0f}): "
            for tag, nice in (("random", "rand"), ("pop_greedy", "blind"),
                              ("aware_greedy", "aware")):
                v = summary[f"wind_{wind}/K={K}/{tag}"]
                line += f"{nice}={v['mean']:.0f}+-{v['std']:.0f}  "
            print(line)

    out_path.write_text(json.dumps({"per_run": rows, "summary": summary},
                                   indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
