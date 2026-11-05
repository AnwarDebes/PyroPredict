<div align="center">

<img src="assets/banner.svg" alt="PyroPredict" width="100%"/>

<br/>

[![Release](https://img.shields.io/github/v/release/AnwarDebes/PyroPredict?color=fb923c&label=release)](https://github.com/AnwarDebes/PyroPredict/releases)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-10%20passing-brightgreen)](tests/test_pyropredict.py)
[![Paper](https://img.shields.io/badge/paper-PDF-b31b1b)](paper/pyropredict.pdf)

**Real-time wildfire spread forecasting + forecast-aware evacuation routing + crew deployment.**

</div>

---

PyroPredict is a research prototype that links a wildfire spread forecast
to the two decisions that depend on it: which roads residents should take
out, and where a few fire crews should go. On a synthetic
California-chaparral landscape, routing by the current fire alone sent
27.2% of residents onto roads the fire reached before they did; routing
around the forecast trapped none (`results/evacuation.json`, 3 seeds).
The landscape and weather are synthetic, so read the limitations below
alongside the headline numbers.

▶ See this project in the film *Show Its Work*: https://youtu.be/pefnyZ-oCcM?t=2522

The January 2025 Eaton and Palisades fires killed 29 people and destroyed
16,000+ structures near Los Angeles. Operational cellular-automaton +
Rothermel spread models underestimated the fires by ~10×. Evacuation
routing systems (Waze, county VEOR feeds) didn't use spread forecasts.
Fire-crew placement was decided by the Incident Commander on intuition.

PyroPredict is an end-to-end open-source pipeline that addresses all
three gaps in pure NumPy on a single CPU.

The paper is at [`paper/pyropredict.pdf`](paper/pyropredict.pdf).

## Quick start

```bash
pip install -e ".[dev]"  # numpy, scipy, matplotlib + pytest
pytest -q tests/         # 10 unit tests, ~1.5s
make -B reproduce        # all 3 experiments, ~30s on CPU
make paper               # figures + paper/pyropredict.pdf (needs pdflatex + bibtex)
```

`results/*.json` ship with the repo, so a plain `make reproduce` can
report nothing to do; `-B` forces the re-run. Without make:

```bash
python experiments/spread_accuracy.py
python experiments/evacuation.py
python experiments/resources.py
python scripts/make_figures.py   # writes paper/figures/*.{png,pdf}
```

## What it does

1. **Landscape model**: fuel, terrain, roads, water, population on a 2D grid.
2. **Weather**: synthetic Santa Ana / Diablo wind streams + typical-summer baselines.
3. **Rothermel CA spread**: 8-neighbour propagation with wind + slope corrections.
4. **Hybrid CA + ridge residual**: closed-form bias-correction multiplier.
5. **Forecast-aware evacuation router**: Dijkstra on road graph with
   dynamically-blocked edges from the spread forecast.
6. **Forecast-aware crew placement**: greedy submodular maximisation
   of expected population protected.

## What's in the box

| Path | Purpose |
|---|---|
| `pyropredict/landscape.py`    | 5 fuel archetypes + synthetic landscapes |
| `pyropredict/weather.py`      | Santa Ana / typical summer streams |
| `pyropredict/spread.py`       | Rothermel + 8-neighbour CA |
| `pyropredict/forecast.py`     | Hybrid CA + ridge multiplier |
| `pyropredict/evacuation.py`   | Forecast-aware Dijkstra router |
| `pyropredict/resources.py`    | Greedy submodular crew placement |
| `tests/`                      | 10 unit tests, all green |
| `experiments/spread_accuracy.py`    | CA vs hybrid IoU across 3 spotting intensities |
| `experiments/evacuation.py`         | Naive vs forecast-aware routing |
| `experiments/resources.py`          | Crew placement comparison |
| `scripts/make_figures.py`           | Build figures from results |
| `paper/pyropredict.tex`             | Paper source |
| `paper/figures/*.{pdf,png}`         | Figures built from `results/*.json` |
| `results/*.json`                    | Raw experiment records |

## Headline results

Means over 3 seeds on the synthetic landscape, from
`results/spread_accuracy.json`, `results/evacuation.json` and
`results/resources.json`.

| Experiment | Result |
|---|---|
| CA IoU under heavy spotting | 0.828 |
| Hybrid IoU under heavy spotting | 0.830 (small gain; residual learner needs spatial awareness) |
| Naive routing residents trapped | **27.2%** (~3,627 people per scenario) |
| Forecast-aware routing residents trapped | **0%** |
| Lives saved per scenario (naive trapped − aware trapped) | **+3,627 ± 155** |
| Crews K=3 forecast-aware, residents protected | ~230 |
| Crews K=3 forecast-blind population-greedy | ~36 |
| Crews K=10 forecast-blind population-greedy | ~183, still below K=3 forecast-aware |

## Honest limitations

- **Spotting model.** Ridge multiplier is a global correction; the
  spatial pattern of ember-driven ignitions needs a CNN/graph net
  residual. No real fire-perimeter data to train this in v0.1.
- **Synthetic landscape.** Real LANDFIRE FBFM13 + USGS DEM + Census
  population integration is future work.
- **Evacuation experiment uses fixed-time road threats** to isolate
  the routing decision, which is why the results are identical at 45,
  65 and 85 km/h wind. Production would derive threat times from the
  spread forecast and inherit its bias.
- **Zero trapped is not zero stranded.** In `results/evacuation.json`
  the forecast-aware router finds no route at all for more residents
  than the naive one (~2,451 vs ~872 per scenario), and ~2,997 per
  scenario reach safety only after the deadline. "Lives saved" counts
  the trapped difference only.
- **No validation against published Palisades / Eaton 2025 perimeters.**
  Data exists; v0.1 hasn't ingested it.
- **Walking-only evacuation.** Mixed-mode (vehicle + walking under
  congestion) router is future work.

## License

MIT.

## Citing

```bibtex
@misc{debes2026pyropredict,
  title  = {PyroPredict: Real-Time Wildfire Spread Forecasting
            with Forecast-Aware Evacuation Routing and Resource Deployment},
  author = {Debes, Anwar},
  year   = {2026},
  note   = {Reference implementation v0.1, May 2026}
}
```
