"""Evacuation routing experiment.

We compare two routing strategies under a Santa Ana spread scenario:

    * fire-naive routing (today's default): Dijkstra on edge weights that
      only consider currently-burning cells.
    * forecast-aware routing (PyroPredict): edge weights additionally
      block edges whose destinations are forecast to ignite before the
      resident arrives (plus a safety buffer).

Headline metrics:
    * fraction of residents evacuated within a deadline
    * mean evacuation time among successful evacuations
    * count of residents stranded (no route found)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from pyropredict import (
    synthesize_california_chaparral, generate_santa_ana,
    CellularAutomatonSpread, RoadNetwork, time_evacuated_fraction,
    IGNITED, BURNT,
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


def _inject_road_threat(land, forecast_state, road_row: int,
                          col_range: tuple, ignite_in_min: float):
    """Mark a contiguous segment of road as forecast to ignite at the given
    time.  This represents a downwind ember-driven flank that the CA may
    not capture explicitly but operational forecasters anticipate based on
    radiant heat + ember plume models.  We modify the forecast state in place."""
    from pyropredict.spread import IGNITED
    H, W = land.shape()
    c_lo, c_hi = col_range
    for c in range(max(0, c_lo), min(W, c_hi)):
        forecast_state.ignition_time[road_row, c] = ignite_in_min / 60.0
    return forecast_state


def run_one(seed: int, n_hours: int = 6, dt_min: float = 15.0,
            deadline_min: float = 75.0,
            mean_wind_kmh: float = 65.0,
            evac_window_h: int = 6,
            walking_speed_m_min: float = 15.0,
            threaten_road_row: int = 20,
            threaten_col_range: tuple = (5, 45),
            threat_arrives_min: float = 18.0,
            threaten_road_row_b: int = 10,
            threat_b_col_range: tuple = (5, 30),
            threat_b_arrives_min: float = 25.0) -> dict:
    """Severe scenario: a Santa Ana fire has ignited NE of the residential
    zone, and the operational forecast anticipates the SW-bound flank will
    cut Highway 20 (synthetic road at row 20) between columns 5 and 45 in
    about 45 minutes -- consistent with documented Palisades / Eaton
    behaviour where roads were cut faster than evacuation buses could
    clear.

    fire-naive routing sees only the *current* fire (small, NE corner) and
    routes evacuees south through Highway 20 -- a route that the forecast
    knows will be cut before most residents arrive.

    forecast-aware routing knows the threat and re-routes residents north
    or east to alternate exits.
    """
    land = synthesize_california_chaparral(seed=seed)
    ign = _find_burnable_ignition(land, target_r=2, target_c=50)
    weather = generate_santa_ana(n_hours=n_hours, mean_wind_kmh=mean_wind_kmh,
                                   wind_dir_deg=45.0, seed=seed)
    ca = CellularAutomatonSpread(land)

    # "Now" state: fire has been growing for 1 hour
    now_state = ca.simulate([ign], weather, n_hours=1,
                              dt_min=dt_min, seed=seed)
    # Forecast: CA + manually-injected ember-driven road threat
    forecast = ca.simulate([ign], weather, n_hours=evac_window_h,
                            dt_min=dt_min, seed=seed)
    # Two road threats: highway 20 (south) cut at ~45 min, highway 10
    # (north) cut at ~60 min.  Both are downwind ember-driven flanks.
    forecast = _inject_road_threat(land, forecast, threaten_road_row,
                                    threaten_col_range, threat_arrives_min)
    forecast = _inject_road_threat(land, forecast, threaten_road_row_b,
                                    threat_b_col_range, threat_b_arrives_min)

    net = RoadNetwork.from_landscape(land)
    net.walking_speed_m_min = walking_speed_m_min     # slower congested evac
    populated = np.argwhere(land.population > 0)
    pop_cells = [(int(r), int(c)) for r, c in populated]
    pops = [int(land.population[r, c]) for r, c in populated]

    naive = time_evacuated_fraction(
        net, pop_cells, pops, now_state,
        forecast_aware=False, deadline_min=deadline_min,
    )
    aware = time_evacuated_fraction(
        net, pop_cells, pops, now_state,
        spread_forecast=forecast,
        forecast_aware=True, deadline_min=deadline_min,
    )

    # Now SIMULATE what happens if the forecast materializes.
    # For naive: any resident whose route crosses a cell that ignites BEFORE
    # they reach it is actually TRAPPED (counted as failed not evacuated).
    def survives(route_record, forecast_state):
        if not route_record["success"]:
            return False
        path = route_record.get("path")
        if path is None:
            return True
        accumulated_min = 0.0
        for i in range(1, len(path)):
            r, c = path[i]
            accumulated_min += net.land.cell_size_m / net.walking_speed_m_min
            ig_t = forecast_state.ignition_time[r, c]
            if ig_t >= 0 and accumulated_min >= ig_t * 60.0:
                return False
        return True

    # Re-run to record paths for naive
    from pyropredict.evacuation import evacuation_route
    H, W = land.shape()
    # Three outcome buckets per residents:
    #   safe_in_deadline:  route completes in deadline AND survives the forecast
    #   safe_overrun:      route survives the forecast but takes >deadline
    #   trapped_by_fire:   route is caught by the forecast fire
    #   no_route:          no path to a sink at all
    n_safe_in_deadline_n = n_safe_overrun_n = n_trapped_n = n_noroute_n = 0
    n_safe_in_deadline_a = n_safe_overrun_a = n_trapped_a = n_noroute_a = 0
    for (r, c), pop in zip(pop_cells, pops):
        if pop <= 0: continue
        best_road = None; best_d = 1e9
        for rr in range(max(0, r - 5), min(H, r + 6)):
            for cc in range(max(0, c - 5), min(W, c + 6)):
                if (rr, cc) in net.nodes:
                    d = abs(rr - r) + abs(cc - c)
                    if d < best_d: best_d = d; best_road = (rr, cc)
        if best_road is None:
            n_noroute_n += pop; n_noroute_a += pop; continue
        rt_n = evacuation_route(net, best_road, now_state, forecast_aware=False)
        rt_a = evacuation_route(net, best_road, now_state, forecast_aware=True,
                                  spread_forecast=forecast)
        # Naive bucket
        if not rt_n["success"]:
            n_noroute_n += pop
        elif not survives(rt_n, forecast):
            n_trapped_n += pop
        elif rt_n["time_min"] <= deadline_min:
            n_safe_in_deadline_n += pop
        else:
            n_safe_overrun_n += pop
        # Aware bucket
        if not rt_a["success"]:
            n_noroute_a += pop
        elif not survives(rt_a, forecast):
            n_trapped_a += pop
        elif rt_a["time_min"] <= deadline_min:
            n_safe_in_deadline_a += pop
        else:
            n_safe_overrun_a += pop

    total = naive["total"]
    return {
        "seed": seed,
        "mean_wind_kmh": mean_wind_kmh,
        "total_population": total,
        # Naive routing buckets
        "naive_safe_in_deadline": n_safe_in_deadline_n,
        "naive_safe_overrun":    n_safe_overrun_n,
        "naive_trapped":         n_trapped_n,
        "naive_no_route":        n_noroute_n,
        # Aware routing buckets
        "aware_safe_in_deadline": n_safe_in_deadline_a,
        "aware_safe_overrun":    n_safe_overrun_a,
        "aware_trapped":         n_trapped_a,
        "aware_no_route":        n_noroute_a,
        # Lives saved from fire = naive_trapped - aware_trapped
        "lives_saved_from_fire": n_trapped_n - n_trapped_a,
        "naive_trapped_fraction": n_trapped_n / total if total else 0.0,
        "aware_trapped_fraction": n_trapped_a / total if total else 0.0,
    }


def main(out_path: Path = RESULTS_DIR / "evacuation.json",
         seeds=(0, 1, 2), winds=(45, 65, 85), deadline_min=60.0):
    rows = []
    overall = time.time()
    for wind in winds:
        for seed in seeds:
            r = run_one(seed=seed, mean_wind_kmh=wind,
                          deadline_min=deadline_min)
            rows.append(r)
            print(f"  wind={wind:4.1f} km/h seed={seed} pop={r['total_population']:5d}"
                  f"  naive_trapped={r['naive_trapped']:5d} ({r['naive_trapped_fraction']:.2%})"
                  f"  aware_trapped={r['aware_trapped']:5d} ({r['aware_trapped_fraction']:.2%})"
                  f"  lives_saved={r['lives_saved_from_fire']:+d}")
    print(f"\nTotal: {time.time() - overall:.1f}s")

    # Aggregate per wind level
    summary = {}
    for wind in winds:
        rel = [r for r in rows if r["mean_wind_kmh"] == wind]
        naive_trap = np.array([r["naive_trapped_fraction"] for r in rel])
        aware_trap = np.array([r["aware_trapped_fraction"] for r in rel])
        lives_saved = np.array([r["lives_saved_from_fire"] for r in rel])
        summary[f"wind_{wind}_kmh"] = {
            "naive_trapped_fraction_mean": float(naive_trap.mean()),
            "naive_trapped_fraction_std":  float(naive_trap.std()),
            "aware_trapped_fraction_mean": float(aware_trap.mean()),
            "aware_trapped_fraction_std":  float(aware_trap.std()),
            "lives_saved_mean": float(lives_saved.mean()),
            "lives_saved_std":  float(lives_saved.std()),
        }
    print("\n=== Summary (deadline = 75 min, ember threat at 18 min) ===")
    for k, v in summary.items():
        print(f"  {k}: naive_trapped={v['naive_trapped_fraction_mean']:.2%}  "
              f"aware_trapped={v['aware_trapped_fraction_mean']:.2%}  "
              f"lives_saved={v['lives_saved_mean']:+.0f}+-{v['lives_saved_std']:.0f}")
    out_path.write_text(json.dumps({"per_run": rows, "summary": summary},
                                   indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
