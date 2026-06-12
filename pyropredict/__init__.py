"""PyroPredict: Real-Time Wildfire Spread Forecasting.

A hybrid cellular-automaton + machine-learning system for predicting
wildfire spread at hourly resolution, paired with an evacuation router
and resource-deployment optimiser.

The Jan 2025 LA Eaton/Palisades fires demonstrated that existing
operational models underestimated fire potential by 10x.  PyroPredict
combines Rothermel-style rate-of-spread physics with a ridge-regression
residual learner that captures systematic bias, and deploys the spread
forecast into a Dijkstra evacuation router with dynamically blocked
edges.
"""

from .landscape import (
    Landscape, FuelModel, FUEL_MODELS,
    synthesize_mediterranean_landscape,
    synthesize_california_chaparral,
    synthesize_boreal_forest,
)
from .weather import WeatherSeries, generate_santa_ana, generate_typical_summer
from .spread import (
    CellularAutomatonSpread, rothermel_rate_of_spread,
    UNBURNT, IGNITED, BURNT, UNBURNABLE, SpreadState,
)
from .forecast import HybridForecaster, ridge_residual_fit
from .evacuation import RoadNetwork, evacuation_route, time_evacuated_fraction
from .resources import optimal_crew_placement

__version__ = "0.1.0"

__all__ = [
    "Landscape", "FuelModel", "FUEL_MODELS",
    "synthesize_mediterranean_landscape",
    "synthesize_california_chaparral",
    "synthesize_boreal_forest",
    "WeatherSeries", "generate_santa_ana", "generate_typical_summer",
    "CellularAutomatonSpread", "rothermel_rate_of_spread",
    "HybridForecaster", "ridge_residual_fit",
    "RoadNetwork", "evacuation_route", "time_evacuated_fraction",
    "optimal_crew_placement",
]
