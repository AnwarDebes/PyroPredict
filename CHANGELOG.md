# Changelog

All notable changes to PyroPredict are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-06-12

Reference implementation accompanying the paper.

### Added

- Landscape model: fuel, terrain, roads, water, and population on a 2D
  grid, with 5 fuel archetypes and synthetic landscape generation.
- Weather streams: Santa Ana / Diablo wind events and typical-summer
  baselines.
- Rothermel cellular-automaton spread: 8-neighbour propagation with
  wind and slope corrections.
- Hybrid forecaster: CA backbone with a closed-form ridge
  bias-correction multiplier.
- Forecast-aware evacuation router: Dijkstra over the road graph with
  edges dynamically blocked by the spread forecast.
- Forecast-aware crew placement: greedy submodular maximisation of
  expected population protected.
- Three reproducible experiments (spread accuracy, evacuation,
  resources), about 30 seconds total on a single CPU.
- Figure-generation script, LaTeX paper, 10 unit tests.

### Known limitations (v0.1)

- Global ridge correction; the spatial pattern of ember spotting needs
  a spatial residual learner.
- Synthetic landscapes; LANDFIRE/DEM/Census integration is future work.
- Not yet validated against published Palisades/Eaton 2025 perimeters.

[0.1.0]: https://github.com/AnwarDebes/PyroPredict/releases/tag/v0.1.0
