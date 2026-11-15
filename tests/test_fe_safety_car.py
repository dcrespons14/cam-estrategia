import unittest
from unittest.mock import patch, Mock

from race_models.fe.config import GRID, RaceConfig
from race_models.fe.engine.safety_car import generate_sc_laps, sc_probability, resolve_activations
from race_models.fe.engine.simulator import simulate_race
from race_models.fe.monte_carlo import run_monte_carlo


class SafetyCarTests(unittest.TestCase):
    def test_non_activators_finish_last_in_stable_order(self):
        plans = {car.car_number: (3,) for car in GRID}
        for car in GRID[:3]:
            plans[car.car_number] = (24,)
        config = RaceConfig(fixed_activations=plans)
        with patch('race_models.fe.engine.simulator.generate_sc_laps', return_value=(23, 24, 25)):
            race = simulate_race(config, seed=42, sc=True)
            mc = run_monte_carlo(config, 1, [(24,)], simulations=2, seed=42, sc=True)
        missing = {car.car_number for car in race.cars if not car.activations_used}
        on_track = race.history[-1]
        expected = tuple(n for n in on_track if n not in missing) + tuple(n for n in on_track if n in missing)
        self.assertEqual(race.final_order, expected)
        self.assertEqual(set(race.final_order[-3:]), missing)
        self.assertEqual(race.history[-1], race.history[-2])
        self.assertEqual(mc.strategies[0].final_positions, (expected.index(94) + 1,) * 2)

    def test_all_unactivated_keep_order(self):
        config = RaceConfig(fixed_activations={car.car_number: (25,) for car in GRID})
        with patch('race_models.fe.engine.simulator.generate_sc_laps', return_value=(23, 24, 25)):
            race = simulate_race(config, seed=42, sc=True)
        self.assertEqual(race.final_order, race.history[-1])

    def test_schedule_and_probability_boundaries(self):
        self.assertEqual([sc_probability(i, 25) for i in (1, 5, 6, 20, 21, 25)],
                         [.08, .08, .02, .02, .08, .08])
        self.assertEqual([sc_probability(i, 30) for i in (5, 6, 25, 26, 30)],
                         [.08, .02, .02, .08, .08])
        rng = Mock()
        rng.random.side_effect = [0, 1, 1, 0, 1]
        with patch('race_models.fe.engine.safety_car.Random', return_value=rng):
            self.assertEqual(generate_sc_laps(9, 42), (1, 2, 3, 6, 7, 8))
        self.assertEqual(rng.random.call_count, 5)

    def test_delay_expiry_and_no_overtaking(self):
        with patch('race_models.fe.engine.simulator.generate_sc_laps', return_value=(4, 5, 6)):
            race = simulate_race(RaceConfig(fixed_activations={94: (3,), 27: (5,)}), seed=42, sc=True)
        for lap in (4, 5, 6):
            self.assertEqual(race.history[lap], race.history[lap - 1])
        cars = {car.car_number: car for car in race.cars}
        self.assertEqual(cars[94].activation_laps, (3,))
        self.assertEqual(cars[27].planned_activation_laps, (5,))
        self.assertEqual(cars[27].activation_laps, (7,))
        from race_models.fe.engine.simulator import update_power_modes
        update_power_modes(race.cars, 7, race.race_config)
        self.assertFalse(cars[94].is_in_attack_mode)
        self.assertTrue(all(not set(car.activation_laps) & {4, 5, 6} for car in race.cars))

    def test_pending_and_multiple_activations(self):
        self.assertEqual(resolve_activations((20,), (18, 19, 20), 25, 3), (21,))
        self.assertEqual(resolve_activations((24,), (23, 24, 25), 25, 3), ())
        self.assertEqual(resolve_activations((3, 7), (3, 4, 5), 25, 3), (6, 10))

    def test_sc_off_ignores_schedule(self):
        with patch('race_models.fe.engine.simulator.generate_sc_laps') as generator:
            race = simulate_race(RaceConfig(), seed=42, sc=False)
        generator.assert_not_called()
        self.assertEqual(race.sc_laps, ())
        self.assertTrue(all(car.activation_laps == car.planned_activation_laps for car in race.cars))

    def test_replay_shared_sc_and_actual_grouping(self):
        with patch('race_models.fe.engine.simulator.generate_sc_laps', return_value=(18, 19, 20)):
            result = run_monte_carlo(RaceConfig(), 1,
                                     [(20,), (21,)], simulations=3, seed=42, sc=True)
            self.assertEqual(len(result.group_by_actual_activations()), 1)
            group = result.group_by_actual_activations()[0]
            self.assertEqual(group.activation_laps, (21,))
            self.assertEqual(len(group.final_positions), 6)
            for strategy_index in (0, 1):
                race = result.get_race(0, strategy_index)
                self.assertEqual(race.sc_laps, (18, 19, 20))
                self.assertEqual(race.history[-1].index(94) + 1,
                                 result.strategies[strategy_index].final_positions[0])
        result = run_monte_carlo(RaceConfig(), 1,
                                 [(3,), (8,)], simulations=5, seed=None, sc=True)
        for i in range(5):
            self.assertEqual(result.get_race(i, 0).sc_laps, result.get_race(i, 1).sc_laps)
            self.assertEqual(result.get_race(i, 0), result.get_race(i, 0))
