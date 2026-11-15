import unittest

import numpy as np

from race_analysis.overtaking_model.overtaking import LogisticFit
from race_analysis.tyre_deg.pace import RacePace
from race_models.f1.models import (RaceModel, base_pace_from_race_pace, overtaking_probability,
                                   tyre_deg, tyre_deg_from_race_pace)

PACE = RacePace(
    year=2025,
    base_pace={1: 72.0, 44: 72.3},
    compound_offset={"MEDIUM": 0.0, "SOFT": -0.5, "HARD": 0.4},
    degradation={"MEDIUM": 0.08, "SOFT": 0.15, "HARD": 0.05},
    rmse=0.0,
)
ACRONYMS = {1: "VER", 44: "HAM"}


class TyreDegTests(unittest.TestCase):
    def test_linear(self):
        np.testing.assert_allclose(tyre_deg([0.0, 0.1], [1, 2, 11]), [0.0, 0.1, 1.0])

    def test_quadratic(self):
        # Vida 5 -> t = 4: 0.2 + 0.1·4 + 0.01·16 = 0.76
        self.assertAlmostEqual(float(tyre_deg([0.2, 0.1, 0.01], 5)), 0.76)


class OvertakingProbabilityTests(unittest.TestCase):
    def test_half_without_intercept(self):
        self.assertAlmostEqual(float(overtaking_probability([0.0, 1.0], 0.0)), 0.5)

    def test_matches_logistic_fit(self):
        fit = LogisticFit(intercept=-3.0, slope=2.9, samples=100, log_loss=0.3)
        delta_pace = np.linspace(-2, 3, 11)
        np.testing.assert_allclose(overtaking_probability([fit.intercept, fit.slope], delta_pace),
                                   fit.probability(delta_pace))


class RaceModelTests(unittest.TestCase):
    def setUp(self):
        self.model = RaceModel(
            base_pace=base_pace_from_race_pace(PACE, ACRONYMS),
            tyre_deg=tyre_deg_from_race_pace(PACE),
            overtaking_lr=[-3.0, 2.9],
        )

    def test_adapters(self):
        self.assertEqual(self.model.base_pace, {"VER": 72.0, "HAM": 72.3})
        self.assertEqual(self.model.tyre_deg, {"M": [0.0, 0.08], "S": [-0.5, 0.15], "H": [0.4, 0.05]})

    def test_matches_race_pace(self):
        for number, driver in ACRONYMS.items():
            for compound, short in (("SOFT", "S"), ("MEDIUM", "M"), ("HARD", "H")):
                for life in (1, 10, 25):
                    self.assertAlmostEqual(float(self.model.lap_time(driver, short, life)),
                                           float(PACE.predict(number, compound, life)[0]))

    def test_stint_on_new_tyres(self):
        np.testing.assert_allclose(self.model.stint_lap_times("VER", "M", laps=3), [72.0, 72.08, 72.16])

    def test_stint_on_used_tyres(self):
        times = self.model.stint_lap_times("VER", "M", laps=2, start_life=4)
        np.testing.assert_allclose(times, [72.24, 72.32])

    def test_overtaking_probability(self):
        self.assertAlmostEqual(float(self.model.overtaking_probability(3.0 / 2.9)), 0.5)

    def test_unknown_driver_or_compound(self):
        with self.assertRaises(ValueError):
            self.model.lap_time("ALO", "M", 1)
        with self.assertRaises(ValueError):
            self.model.lap_time("VER", "I", 1)

    def test_empty_coefficients(self):
        with self.assertRaises(ValueError):
            RaceModel(base_pace={"VER": 72.0}, tyre_deg={"M": []}, overtaking_lr=[0.0, 1.0])
        with self.assertRaises(ValueError):
            RaceModel(base_pace={}, tyre_deg={"M": [0.0, 0.1]}, overtaking_lr=[0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
