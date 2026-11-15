import unittest
from dataclasses import replace

from race_models.fe.config import GRID, RaceConfig
from race_models.fe.engine.grid import create_grid
from race_models.fe.engine.simulator import simulate_race
from race_models.fe.monte_carlo import StrategyResult, run_monte_carlo


class MonteCarloTests(unittest.TestCase):
    def test_selection_by_starting_position(self):
        for position in (1, 13, 20):
            result = run_monte_carlo(RaceConfig(), position,
                                     [(3,)], simulations=2, seed=42)
            self.assertEqual(result.starting_position, position)
            car_number = GRID[position - 1].car_number
            for index, finish in enumerate(result.strategies[0].final_positions):
                race = result.get_race(index)
                self.assertEqual(race.history[0][position - 1], car_number)
                self.assertEqual(race.race_config.fixed_activations[car_number], (3,))
                self.assertEqual(race.history[-1].index(car_number) + 1, finish)
        for position in (0, -1, 21, 1.5, True):
            with self.assertRaises(ValueError):
                run_monte_carlo(RaceConfig(), position,
                                [(3,)], simulations=2)

    def test_replay_matches_sampled_races(self):
        config = RaceConfig(fixed_activations={27: (5,)})
        for seed in (42, None):
            result = run_monte_carlo(config, 1, [(3,), (8,)], simulations=3, seed=seed)
            for strategy_index, strategy in enumerate(result.strategies):
                for race_index, scenario_seed in enumerate(result.scenario_seeds):
                    direct_config = replace(config, fixed_activations={27: (5,), 94: strategy.activation_laps})
                    expected = simulate_race(direct_config, scenario_seed)
                    replay = result.get_race(race_index, strategy_index)
                    self.assertEqual(replay, expected)
                    self.assertEqual(replay.history[-1].index(94) + 1, strategy.final_positions[race_index])
            for indices in ((-1, 0), (3, 0), (0, -1), (0, 2)):
                with self.assertRaises(IndexError):
                    result.get_race(*indices)

    def test_replay_isolated_from_original_and_returned_config(self):
        config = RaceConfig(fixed_activations={27: (5,)})
        result = run_monte_carlo(config, 1, [(3,)], simulations=2, seed=42)
        original = result.get_race(0)
        config.fixed_activations[27] = (10,)
        replay = result.get_race(0)
        self.assertEqual(replay, original)
        replay.race_config.fixed_activations[27] = (15,)
        replay.cars.clear()
        self.assertEqual(result.get_race(0), original)

    def test_reproducibility_and_candidate_order(self):
        args = (RaceConfig(), 1)
        first = run_monte_carlo(*args, [(3,), (8,)], simulations=8, seed=42)
        self.assertEqual(first, run_monte_carlo(*args, [(3,), (8,)], simulations=8, seed=42))
        reverse = run_monte_carlo(*args, [(8,), (3,)], simulations=8, seed=42)
        self.assertEqual(first.strategies, tuple(reversed(reverse.strategies)))

    def test_shared_rivals_and_direct_simulation(self):
        config = RaceConfig(fixed_activations={27: (5,)})
        result = run_monte_carlo(config, 1, [(3,), (8,)], simulations=4, seed=3)
        for index, seed in enumerate(result.scenario_seeds):
            rival_plans = []
            for strategy in result.strategies:
                candidate = replace(config, fixed_activations={27: (5,), 94: strategy.activation_laps})
                grid = create_grid(candidate, seed)
                rival_plans.append({car.car_number: car.activation_laps for car in grid if car.car_number != 94})
                direct = simulate_race(candidate, seed)
                self.assertEqual(strategy.final_positions[index], direct.history[-1].index(94) + 1)
            self.assertEqual(rival_plans[0], rival_plans[1])
            self.assertEqual(rival_plans[0][27], (5,))
        self.assertEqual(config.fixed_activations, {27: (5,)})

    def test_metrics(self):
        result = StrategyResult((3,), (1, 2, 3, 6))
        self.assertEqual(result.mean_position, 3)
        self.assertEqual(result.points, (25, 18, 15, 8))
        self.assertEqual(result.mean_points, 16.5)
        self.assertGreater(result.standard_error, 0)

    def test_points_for_all_finishing_positions(self):
        result = StrategyResult((3,), tuple(range(1, 21)))
        self.assertEqual(result.points, (25, 18, 15, 12, 10, 8, 6, 4, 2, 1) + (0,) * 10)

    def test_invalid_inputs(self):
        for extra in ({'simulations': 1}, {'starting_position': 999}, {'activation_plans': []},
                      {'activation_plans': [(3,), (3,)]}, {'activation_plans': [(2,)]}):
            args = dict(race_config=RaceConfig(),
                        starting_position=1, activation_plans=[(3,)], simulations=2)
            args.update(extra)
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                run_monte_carlo(**args)

    def test_multiple_activations(self):
        result = run_monte_carlo(RaceConfig(activations=2),
                                 1, [(3, 10), (6, 15)], simulations=3, seed=1)
        self.assertEqual(len(result.strategies), 2)
        self.assertTrue(all(1 <= p <= 20 for s in result.strategies for p in s.final_positions))


if __name__ == '__main__':
    unittest.main()
