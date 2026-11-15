"""Tabular Monte Carlo summaries."""
import pandas as pd

from ..monte_carlo import MonteCarloResult


def monte_carlo_dataframe(result: MonteCarloResult, by_actual: bool = False) -> pd.DataFrame:
    """Return numeric results ordered by mean points, then mean position."""
    groups = result.group_by_actual_activations() if by_actual else result.strategies
    groups = sorted(groups, key=lambda item: (-item.mean_points, item.mean_position))
    return pd.DataFrame([
        {
            "Activaciones": item.activation_laps,
            "Puntos medios": item.mean_points,
            "STD puntos": item.std_points,
            "Pos. media": item.mean_position,
            "STD pos.": item.std_position,
            "Carreras": len(item.final_positions),
        }
        for item in groups
    ])
