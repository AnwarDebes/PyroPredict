"""Evacuation routing: Dijkstra on the road graph with dynamically
fire-blocked edges based on the forecast spread state.

Roads in the landscape are cells with ``is_road = True``.  We extract a
graph whose nodes are road cells and edges connect adjacent road cells
(4-connectivity).  The edge cost is the cell distance plus a large
penalty if the destination cell is currently IGNITED or expected to
ignite within the resident's evacuation travel time.

Sinks (safe exits) are road cells on the boundary of the grid that
remain unburnt at the simulation horizon -- the "evacuation routes".

The optimiser returns, for every populated cell, the shortest fire-free
route to a sink AND the time to reach that sink at walking pace.  We
compare two strategies:

    * fire_naive routing:  Dijkstra on static edge costs (current
      operational systems' default behaviour).
    * forecast_aware routing:  Dijkstra on costs that include the
      expected fire-arrival time at each road segment over the next
      ``forecast_horizon_h`` hours.

The headline metric is fraction of residents successfully evacuated
within ``deadline_h``.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from .landscape import Landscape
from .spread import SpreadState, IGNITED, BURNT


# 4-connectivity for road graphs (8 would jump diagonals through buildings)
GRID_NEIGHBOURS_4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]


@dataclass
class RoadNetwork:
    """Road graph extracted from a Landscape."""
    land: Landscape
    nodes: Set[Tuple[int, int]]                       # road cells
    sinks: List[Tuple[int, int]]                      # boundary safe exits
    walking_speed_m_min: float = 60.0                 # ~3.6 km/h evacuation pace

    @classmethod
    def from_landscape(cls, land: Landscape) -> "RoadNetwork":
        H, W = land.shape()
        nodes = {(r, c) for r in range(H) for c in range(W) if land.is_road[r, c]}
        sinks = [(r, c) for (r, c) in nodes
                  if r == 0 or r == H - 1 or c == 0 or c == W - 1]
        return cls(land=land, nodes=nodes, sinks=sinks)

    def edge_weight(self, n1: Tuple[int, int], n2: Tuple[int, int],
                     state: SpreadState, fire_penalty: float = 1e6) -> float:
        """Time (minutes) to traverse the edge from n1 to n2, with a large
        penalty if the destination is currently or imminently burning."""
        r1, c1 = n1; r2, c2 = n2
        base_time = self.land.cell_size_m / self.walking_speed_m_min
        s2 = state.state[r2, c2]
        if s2 in (IGNITED, BURNT):
            return fire_penalty
        return base_time

    def forecast_aware_weight(
        self, n1: Tuple[int, int], n2: Tuple[int, int],
        spread_forecast: SpreadState, accumulated_min: float,
        fire_buffer_min: float = 30.0, fire_penalty: float = 1e6,
    ) -> float:
        """If the forecast says the destination cell ignites BEFORE we
        arrive (plus a safety buffer), block the edge."""
        r2, c2 = n2
        ig_t = spread_forecast.ignition_time[r2, c2]
        base_time = self.land.cell_size_m / self.walking_speed_m_min
        if ig_t < 0:                  # never ignites in forecast horizon
            return base_time
        # ig_t is in hours from simulation start; convert to minutes
        ignite_min = ig_t * 60.0
        arrival_min = accumulated_min + base_time
        if arrival_min + fire_buffer_min >= ignite_min:
            return fire_penalty
        return base_time


def evacuation_route(
    network: RoadNetwork, source: Tuple[int, int],
    spread_state: SpreadState, forecast_aware: bool = False,
    spread_forecast: Optional[SpreadState] = None,
    fire_buffer_min: float = 5.0,
) -> Dict:
    """Dijkstra from ``source`` to the nearest sink.

    Returns dict with ``path`` (list of cells), ``time_min`` (total travel
    time in minutes), and ``success`` (False if no fire-free path exists).
    """
    if source not in network.nodes:
        return {"path": [], "time_min": float("inf"), "success": False}
    if forecast_aware and spread_forecast is None:
        forecast_aware = False
    dist = {source: 0.0}
    prev: Dict[Tuple[int, int], Tuple[int, int]] = {}
    pq = [(0.0, source)]
    found = None
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")) + 1e-9:
            continue
        if u in network.sinks:
            found = u; break
        for dr, dc in GRID_NEIGHBOURS_4:
            v = (u[0] + dr, u[1] + dc)
            if v not in network.nodes:
                continue
            if forecast_aware:
                w = network.forecast_aware_weight(u, v, spread_forecast, d,
                                                    fire_buffer_min=fire_buffer_min)
            else:
                w = network.edge_weight(u, v, spread_state)
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    if found is None or dist[found] >= 1e5:
        return {"path": [], "time_min": float("inf"), "success": False}
    # Reconstruct path
    path = [found]
    cur = found
    while cur in prev:
        cur = prev[cur]
        path.append(cur)
    path.reverse()
    return {"path": path, "time_min": float(dist[found]), "success": True}


def time_evacuated_fraction(
    network: RoadNetwork, populated_cells: List[Tuple[int, int]],
    populations: List[int], spread_state: SpreadState,
    spread_forecast: Optional[SpreadState] = None,
    deadline_min: float = 60.0,
    forecast_aware: bool = False,
) -> Dict:
    """For every populated cell find the nearest ROAD cell, route from there,
    and accumulate evacuated residents (path completed within ``deadline_min``)."""
    total_pop = sum(populations)
    evacuated = 0
    failed = 0
    per_household = []
    H, W = network.land.shape()
    for (r, c), pop in zip(populated_cells, populations):
        if pop <= 0:
            continue
        # Find nearest road cell within 5-cell radius
        best_road = None; best_d = float("inf")
        for rr in range(max(0, r - 5), min(H, r + 6)):
            for cc in range(max(0, c - 5), min(W, c + 6)):
                if (rr, cc) in network.nodes:
                    d = abs(rr - r) + abs(cc - c)
                    if d < best_d:
                        best_d = d; best_road = (rr, cc)
        if best_road is None:
            failed += pop
            per_household.append({"cell": (int(r), int(c)), "pop": int(pop),
                                   "success": False, "time_min": float("inf")})
            continue
        route = evacuation_route(network, best_road, spread_state,
                                  forecast_aware=forecast_aware,
                                  spread_forecast=spread_forecast)
        travel = route["time_min"]
        if route["success"] and travel <= deadline_min:
            evacuated += pop
            per_household.append({"cell": (int(r), int(c)), "pop": int(pop),
                                   "success": True, "time_min": float(travel)})
        else:
            failed += pop
            per_household.append({"cell": (int(r), int(c)), "pop": int(pop),
                                   "success": False, "time_min": float(travel)})
    return {"evacuated": int(evacuated), "failed": int(failed),
            "total": int(total_pop),
            "fraction_evacuated": float(evacuated / total_pop) if total_pop > 0 else 0.0,
            "per_household": per_household}
