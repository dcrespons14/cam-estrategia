import unittest

import numpy as np
import pandas as pd

from race_analysis.ingestion.openf1 import RaceData
from unittest.mock import patch

from race_analysis.overtaking_model.overtaking import (OvertakingData, attack_situations, classify_overtakes,
                                                       find_overtakes, fit_logistic)
from race_analysis.tyre_deg.pace import RacePace, fit_pooled_race_pace, fit_race_pace


class LogisticRegressionTests(unittest.TestCase):
    def test_recovers_parameters(self):
        rng = np.random.default_rng(0)
        x = rng.uniform(-3, 3, 20000)
        y = rng.uniform(size=x.size) < 1 / (1 + np.exp(-(-1.0 + 2.0 * x)))
        result = fit_logistic(x, y)
        self.assertAlmostEqual(result.intercept, -1.0, delta=0.06)
        self.assertAlmostEqual(result.slope, 2.0, delta=0.08)
        self.assertAlmostEqual(result.x_for(0.5), 0.5, delta=0.03)
        self.assertAlmostEqual(float(result.probability(result.x_for(0.25))), 0.25)


class RacePaceTests(unittest.TestCase):
    def test_recovers_base_pace_compounds_and_degradation(self):
        base = {1: 80.0, 2: 80.8}
        offset = {"MEDIUM": 0.0, "SOFT": -0.4}
        slope = {"MEDIUM": 0.05, "SOFT": 0.12}
        rows = []
        for driver in base:
            for stint, compound in enumerate(("SOFT", "MEDIUM", "SOFT")):
                for life in range(1, 13):
                    rows.append({"year": 2024, "driver_number": driver, "stint_id": f"{driver}-{stint}",
                                 "compound": compound, "tyre_life": life, "reason": "", "lap_number": life,
                                 "fuel_corrected": base[driver] + offset[compound] + slope[compound] * (life - 1)})
        pace = fit_race_pace(pd.DataFrame(rows))
        self.assertAlmostEqual(pace.base_pace[2] - pace.base_pace[1], 0.8, places=6)
        self.assertAlmostEqual(pace.compound_offset["SOFT"], -0.4, places=6)
        self.assertAlmostEqual(pace.degradation["SOFT"], 0.12, places=6)
        self.assertAlmostEqual(float(pace.predict(1, "MEDIUM", 5)[0]), 80.2, places=6)

    def test_pooled_years_share_tyres_but_not_base_pace(self):
        base = {(2023, 1): 81.0, (2023, 2): 81.5, (2024, 1): 80.0, (2024, 2): 80.8}
        offset = {"MEDIUM": 0.0, "SOFT": -0.4, "HARD": 0.3}
        slope = {"MEDIUM": 0.05, "SOFT": 0.12, "HARD": 0.03}
        evolution = {2023: -0.01, 2024: -0.005}
        # El duro solo se usa en 2023: en 2024 se toma de los otros años.
        compounds = {2023: ("HARD", "MEDIUM", "SOFT"), 2024: ("SOFT", "MEDIUM", "SOFT")}
        rows = []
        for (year, driver), pace in base.items():
            for stint, compound in enumerate(compounds[year]):
                for life in range(1, 13):
                    lap = stint * 12 + life
                    rows.append({"year": year, "driver_number": driver, "stint_id": f"{year}-{driver}-{stint}",
                                 "compound": compound, "tyre_life": life, "reason": "", "lap_number": lap,
                                 "fuel_corrected": pace + offset[compound] + slope[compound] * (life - 1)
                                 + evolution[year] * lap})
        paces = fit_pooled_race_pace(pd.DataFrame(rows))
        self.assertEqual(sorted(paces), [2023, 2024])
        for (year, driver), pace in base.items():
            self.assertAlmostEqual(paces[year].base_pace[driver], pace, places=6)
            self.assertAlmostEqual(paces[year].track_evolution, evolution[year], places=6)
        self.assertEqual(paces[2023].degradation, paces[2024].degradation)
        self.assertAlmostEqual(paces[2024].compound_offset["HARD"], 0.3, places=6)
        self.assertAlmostEqual(paces[2024].degradation["HARD"], 0.03, places=6)
        self.assertAlmostEqual(float(paces[2024].predict(1, "HARD", 11)[0]), 80.6, places=6)

    def test_single_race_fit_rejects_several_years(self):
        rows = [{"year": year, "driver_number": 1, "stint_id": f"{year}-1-0", "compound": "MEDIUM",
                 "tyre_life": life, "reason": "", "lap_number": life, "fuel_corrected": 80.0}
                for year in (2023, 2024) for life in range(1, 8)]
        with self.assertRaisesRegex(ValueError, "fit_pooled_race_pace"):
            fit_race_pace(pd.DataFrame(rows))


class AttackSituationTests(unittest.TestCase):
    START = pd.Timestamp("2024-06-01T13:00:00Z")

    def setUp(self):
        # Coche 1 delante, coche 2 a 0,5 s; el 2 adelanta en la vuelta 6 y el 1 entra a boxes en la 8.
        rows = []
        for driver, delay in ((1, 0.0), (2, 0.5)):
            for lap in range(1, 11):
                rows.append({"driver_number": driver, "lap_number": lap, "lap_time": 80.0,
                             "date_start": (self.START + pd.Timedelta(seconds=80 * (lap - 1) + delay)).isoformat(),
                             "reason": "primera vuelta" if lap == 1 else "", "out_lap": False,
                             "in_lap": driver == 1 and lap == 8, "compound": "MEDIUM",
                             "tyre_life": lap + (10 if driver == 1 else 0)})
        self.laps = pd.DataFrame(rows)
        lap_6 = self.START + pd.Timedelta(seconds=80 * 5)
        positions = pd.DataFrame([
            {"date": self.START, "driver_number": 1, "position": 1},
            {"date": self.START, "driver_number": 2, "position": 2},
            {"date": lap_6 + pd.Timedelta(seconds=40), "driver_number": 2, "position": 1},
            {"date": lap_6 + pd.Timedelta(seconds=40), "driver_number": 1, "position": 2},
        ])
        intervals = pd.DataFrame([
            {"date": self.START + pd.Timedelta(seconds=80 * (lap - 1) - 2), "driver_number": 2, "interval": 0.5}
            for lap in range(2, 7)
        ])
        overtakes = pd.DataFrame([{"date": lap_6 + pd.Timedelta(seconds=40), "overtaking_driver_number": 2,
                                   "overtaken_driver_number": 1, "position": 1}])
        self.data = OvertakingData(overtakes, positions, intervals)
        self.race = RaceData(2024, "Test", 1, 10, pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
        self.pace = RacePace(2024, {1: 80.0, 2: 80.0}, {"MEDIUM": 0.0}, {"MEDIUM": 0.1}, 0.0)

    def test_attacks_and_outcome(self):
        attacks = attack_situations(self.race, self.laps, self.pace, self.data)
        self.assertEqual(list(attacks["lap_number"]), [2, 3, 4, 5, 6])
        self.assertEqual(list(attacks["overtake"]), [False, False, False, False, True])
        # El atacante lleva 10 vueltas menos de neumático: 1 s por vuelta más rápido.
        np.testing.assert_allclose(attacks["delta_tyre_life"], 10)
        np.testing.assert_allclose(attacks["delta_pace"], 1.0)

    def test_overtake_classification(self):
        attacks = attack_situations(self.race, self.laps, self.pace, self.data)
        classes = classify_overtakes(self.race, self.laps, self.data, attacks)
        self.assertEqual(list(classes["reason"]), ["válido"])

    def test_find_overtakes_keeps_only_valid_ones(self):
        # Un segundo cambio de posición en la salida (vuelta 1) no es un adelantamiento válido.
        start = pd.DataFrame([{"date": self.START + pd.Timedelta(seconds=10), "overtaking_driver_number": 1,
                               "overtaken_driver_number": 2, "position": 1}])
        raw = OvertakingData(pd.concat([start, self.data.overtakes], ignore_index=True),
                             self.data.positions, self.data.intervals)
        with patch("race_analysis.overtaking_model.overtaking.download_overtaking_data", return_value=raw):
            data = find_overtakes(self.race, self.laps)
        self.assertEqual(list(data.registered["reason"]), ["salida", "válido"])
        self.assertEqual(len(data.overtakes), 1)
        self.assertEqual(data.overtakes.loc[0, "overtaking_driver_number"], 2)
        # Con solo los válidos, attack_situations encuentra el mismo resultado.
        attacks = attack_situations(self.race, self.laps, self.pace, data)
        self.assertEqual(list(attacks["overtake"]), [False, False, False, False, True])


if __name__ == "__main__":
    unittest.main()
