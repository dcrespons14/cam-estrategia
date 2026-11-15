import unittest

from race_models.fe.config import GRID, RaceConfig
from race_models.fe.engine.grid import create_grid


class RandomActivationTests(unittest.TestCase):
    def test_random_plans_finish_and_do_not_overlap(self):
        for count in (1, 2, 3):
            config = RaceConfig(activations=count)
            plans = set()
            for seed in range(20):
                grid = create_grid(config, seed)
                self.assertEqual(grid, create_grid(config, seed))
                for car in grid:
                    plan = car.activation_laps
                    plans.add(plan)
                    self.assertEqual(len(plan), count)
                    self.assertGreaterEqual(plan[0], 3)
                    self.assertLessEqual(plan[-1], config.total_laps - config.duration)
                    self.assertTrue(all(b - a > config.duration for a, b in zip(plan, plan[1:])))
            self.assertGreater(len(plans), 1)

    def test_exactly_enough_laps(self):
        config = RaceConfig(total_laps=12, activations=2, duration=4)
        self.assertTrue(all(car.activation_laps == (3, 8) for car in create_grid(config)))

    def test_insufficient_laps(self):
        with self.assertRaisesRegex(ValueError, "Not enough laps"):
            create_grid(RaceConfig(total_laps=11, activations=2, duration=4))

    def test_fixed_late_plans_remain_available(self):
        config = RaceConfig(fixed_activations={GRID[0].car_number: (25,)})
        grid = create_grid(config, 42)
        self.assertEqual(grid[0].activation_laps, (25,))
        self.assertTrue(all(car.activation_laps[0] <= 21 for car in grid[1:]))
        fixed = {car.car_number: (3,) for car in GRID}
        create_grid(RaceConfig(total_laps=3, fixed_activations=fixed))
