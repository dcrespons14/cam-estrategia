"""Compare fixed Attack Mode plans against shared random rival scenarios."""

from dataclasses import dataclass, replace
from random import Random
from statistics import mean, stdev
from collections.abc import Sequence
from tqdm.auto import tqdm

from .config import GRID, RaceConfig
from .engine.grid import validate_grid_inputs
from .engine.result import RaceResult
from .engine.simulator import simulate_race


POINTS_BY_POSITION = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)


@dataclass(frozen=True)
class StrategyResult:
    activation_laps: tuple[int, ...]
    final_positions: tuple[int, ...]
    actual_activation_laps: tuple[tuple[int, ...], ...] = ()

    @property
    def mean_position(self) -> float:
        return mean(self.final_positions)

    @property
    def points(self) -> tuple[int, ...]:
        return tuple(
            POINTS_BY_POSITION[position - 1] if 1 <= position <= 10 else 0
            for position in self.final_positions
        )

    @property
    def mean_points(self) -> float:
        return mean(self.points)

    @property
    def std_position(self) -> float:
        """Sample standard deviation; undefined for fewer than two races."""
        return stdev(self.final_positions) if len(self.final_positions) > 1 else float("nan")

    @property
    def std_points(self) -> float:
        """Sample standard deviation; undefined for fewer than two races."""
        return stdev(self.points) if len(self.final_positions) > 1 else float("nan")

    @property
    def standard_error(self) -> float:
        """Sampling uncertainty of the estimated mean, not race variability."""
        return stdev(self.final_positions) / len(self.final_positions) ** 0.5 if len(self.final_positions) > 1 else 0.0


@dataclass(frozen=True)
class MonteCarloResult:
    starting_position: int
    scenario_seeds: tuple[int, ...]
    strategies: tuple[StrategyResult, ...]
    race_config: RaceConfig
    _configurations: tuple[RaceConfig, ...]
    sc: bool = False

    def group_by_actual_activations(self) -> tuple[StrategyResult, ...]:
        """Descriptive groups by executed plan, with unequal sample sizes.

        These pool candidate strategies, including paired/correlated scenarios;
        they are not independent experiments or causal strategy comparisons.
        An empty/short plan means some activations were never executed.
        """
        groups = {}
        for strategy in self.strategies:
            for actual, position in zip(strategy.actual_activation_laps, strategy.final_positions):
                groups.setdefault(actual, []).append(position)
        return tuple(StrategyResult(plan, tuple(positions))
                     for plan, positions in sorted(groups.items()))

    def get_race(self, race_index: int, strategy_index: int = 0) -> RaceResult:
        """Replay one sampled race for plot_race, using zero-based indices.

        Strategy indices follow activation_plans input order. The same race
        index across strategies uses the same rivals. Stored seeds also allow
        replay when the experiment was started with seed=None, without keeping
        every full race history in memory.
        """
        if type(race_index) is not int or not 0 <= race_index < len(self.scenario_seeds):
            raise IndexError("Race index must be between 0 and simulations - 1.")
        if type(strategy_index) is not int or not 0 <= strategy_index < len(self.strategies):
            raise IndexError("Strategy index must be between 0 and number of strategies - 1.")
        config = self._configurations[strategy_index]
        return simulate_race(
            replace(config, fixed_activations=dict(config.fixed_activations or {})),
            seed=self.scenario_seeds[race_index],
            sc=self.sc,
        )


def run_monte_carlo(
    race_config: RaceConfig,
    starting_position: int,
    activation_plans: Sequence[tuple[int, ...]],
    simulations: int = 1000,
    seed: int | None = None,
    sc: bool = False,
) -> MonteCarloResult:
    """
    Run `simulations` races per plan and retain the selected car's results.

    starting_position is one-based: 1 selects the first car in GRID (pole).
    Show a tqdm progress bar for the total races across all plans.

    The selected car's fixed plan is replaced by each candidate. Other fixed
    plans are preserved. Each candidate uses the same scenario seeds, so the
    random rival plans match across candidates. An integer seed reproduces the
    whole experiment; None samples a new experiment. Plans follow the existing
    simulator rules, including activations too late to use their full duration.
    """
    if type(sc) is not bool:
        raise ValueError("sc must be True or False.")
    if type(simulations) is not int or simulations < 2:
        raise ValueError("Simulations must be an integer of at least two.")
    if type(starting_position) is not int or not 1 <= starting_position <= len(GRID):
        raise ValueError(f"Starting position must be an integer between 1 and {len(GRID)}.")
    car_number = GRID[starting_position - 1].car_number
    plans = tuple(tuple(plan) for plan in activation_plans)
    if not plans or len(set(plans)) != len(plans):
        raise ValueError("Provide at least one plan, without duplicates.")

    configurations = []
    for plan in plans:
        fixed = {number: tuple(plan) for number, plan in (race_config.fixed_activations or {}).items()}
        fixed[car_number] = plan
        config = replace(race_config, fixed_activations=fixed)
        validate_grid_inputs(config, fixed)
        configurations.append(config)

    rng = Random(seed)
    scenario_seeds = tuple(rng.getrandbits(64) for _ in range(simulations))
    strategies = []
    total_races = simulations * len(plans)
    with tqdm(total=total_races, desc="Monte Carlo", unit="carrera") as progress:
        for plan, config in zip(plans, configurations):
            positions = []
            actual_plans = []
            for scenario_seed in scenario_seeds:
                result = simulate_race(config, seed=scenario_seed, sc=sc)
                positions.append(result.final_order.index(car_number) + 1)
                actual_plans.append(next(car.activation_laps for car in result.cars if car.car_number == car_number))
                progress.update(1)
            strategies.append(StrategyResult(plan, tuple(positions), tuple(actual_plans)))

    return MonteCarloResult(
        starting_position, scenario_seeds, tuple(strategies), race_config, tuple(configurations), sc
    )
