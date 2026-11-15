import unittest
import warnings

import numpy as np

from race_models.f1.config import GRID, RaceConfig
from race_models.f1.engine.simulator import simulate_race, simulate_strategy
from race_models.f1.engine.strategy import pit_laps, stints_from_stops, strategy_name
from race_models.f1.models import RaceModel

MODEL = RaceModel(
    base_pace={"AAA": 80.0, "BBB": 80.0, "CCC": 80.5},
    tyre_deg={"S": [-0.5, 0.15], "M": [0.0, 0.08], "H": [0.4, 0.05]},
    overtaking_lr=[-3.0, 2.9],
)
# Coches muy separados: no se alcanzan nunca, así que corren como si estuvieran solos.
CONFIG = RaceConfig(base_pace=MODEL.base_pace, tyre_deg=MODEL.tyre_deg, overtaking_lr=MODEL.overtaking_lr,
                    total_laps=10, pit_loss=20.0, start_gap=100.0, grid=("AAA", "BBB", "CCC"))
STRATEGIES = {
    "AAA": [("M", 4), ("H", 6)],
    "BBB": [("S", 5), ("M", 5)],
    "CCC": [("H", 5), ("M", 5)],
}


class StrategyTests(unittest.TestCase):
    def test_pit_laps(self):
        self.assertEqual(pit_laps([("S", 18), ("M", 24), ("M", 24)]), [18, 42])
        self.assertEqual(pit_laps([("M", 66)]), [])

    def test_stints_from_stops_and_name(self):
        stints = stints_from_stops("S", [("M", 22), ("S", 46)], 71)
        self.assertEqual(stints, [("S", 22), ("M", 24), ("S", 25)])
        self.assertEqual(strategy_name(stints), "S - M22 - S46")
        self.assertEqual(strategy_name([("M", 71)]), "M")
        with self.assertRaisesRegex(ValueError, "menor a mayor"):
            stints_from_stops("S", [("M", 40), ("H", 20)], 71)
        with self.assertRaisesRegex(ValueError, "menor a mayor"):
            stints_from_stops("S", [("M", 71)], 71)

    def test_simulate_strategy_changes_only_one_driver(self):
        result = simulate_strategy(CONFIG, STRATEGIES, driver="AAA", starting_tyre="S", stops=[("M", 3)])
        table = result.classification().set_index("driver")
        self.assertEqual(table.loc["AAA", "strategy"], "S - M3")
        self.assertEqual(table.loc["BBB", "strategy"], "S - M5")
        self.assertEqual(table.loc["CCC", "strategy"], "H - M5")
        # seed=42 por defecto: sale la misma carrera que con simulate_race.
        same = simulate_race(CONFIG, {**STRATEGIES, "AAA": [("S", 3), ("M", 7)]}, seed=42)
        self.assertTrue(result.laps.equals(same.laps))

    def test_config_shows_only_the_race_settings(self):
        text = repr(CONFIG)
        self.assertIn("total_laps=10", text)
        self.assertNotIn("base_pace", text)

    def test_config_without_models_cannot_be_simulated(self):
        with self.assertRaisesRegex(ValueError, "base_pace"):
            simulate_race(RaceConfig(), {})

    def test_laps_must_add_up(self):
        with self.assertRaisesRegex(ValueError, "suma 9"):
            simulate_race(CONFIG, {**STRATEGIES, "AAA": [("M", 4), ("H", 5)]})

    def test_unknown_compound(self):
        with self.assertRaisesRegex(ValueError, "Compuesto desconocido"):
            simulate_race(CONFIG, {**STRATEGIES, "AAA": [("I", 4), ("H", 6)]})

    def test_missing_or_unknown_driver(self):
        with self.assertRaisesRegex(ValueError, "Faltan"):
            simulate_race(CONFIG, {"AAA": STRATEGIES["AAA"], "BBB": STRATEGIES["BBB"]})
        with self.assertRaisesRegex(ValueError, "no están en la parrilla"):
            simulate_race(CONFIG, {**STRATEGIES, "ZZZ": STRATEGIES["AAA"]})

    def test_single_compound_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            simulate_race(CONFIG, {**STRATEGIES, "AAA": [("M", 4), ("M", 6)]})
        self.assertTrue(any("un solo compuesto" in str(item.message) for item in caught))


class SimulatorTests(unittest.TestCase):
    def setUp(self):
        self.result = simulate_race(CONFIG, STRATEGIES)
        self.laps = self.result.laps

    def test_total_time_of_one_stop_race(self):
        expected = (MODEL.stint_lap_times("AAA", "M", 4).sum() + MODEL.stint_lap_times("AAA", "H", 6).sum()
                    + CONFIG.pit_loss)
        final = self.laps[(self.laps["driver"] == "AAA") & (self.laps["lap"] == 10)]
        self.assertAlmostEqual(float(final["race_time"].iloc[0]), expected)

    def test_start_gap(self):
        # BBB sale segundo: empieza start_gap por detrás.
        expected = CONFIG.start_gap + MODEL.stint_lap_times("BBB", "S", 5).sum() + CONFIG.pit_loss \
            + MODEL.stint_lap_times("BBB", "M", 5).sum()
        final = self.laps[(self.laps["driver"] == "BBB") & (self.laps["lap"] == 10)]
        self.assertAlmostEqual(float(final["race_time"].iloc[0]), expected)

    def test_pit_lap_and_new_tyres(self):
        aaa = self.laps[self.laps["driver"] == "AAA"].set_index("lap")
        self.assertEqual(aaa["pit"].tolist(), [lap == 4 for lap in range(1, 11)])
        self.assertAlmostEqual(aaa.loc[4, "lap_time"], float(MODEL.lap_time("AAA", "M", 4)) + CONFIG.pit_loss)
        self.assertEqual((aaa.loc[5, "compound"], aaa.loc[5, "tyre_life"]), ("H", 1))
        self.assertEqual(aaa.loc[10, "tyre_life"], 6)

    def test_order_by_race_time(self):
        final = self.result.classification()
        self.assertEqual(tuple(final["driver"]), self.result.final_order)
        self.assertTrue(np.all(np.diff(final["race_time"]) >= 0))
        self.assertEqual(final["stops"].tolist(), [1, 1, 1])

    def test_gaps(self):
        for _, lap in self.laps.groupby("lap"):
            lap = lap.sort_values("position")
            self.assertEqual(lap["gap_to_leader"].iloc[0], 0.0)
            self.assertEqual(lap["interval"].iloc[0], 0.0)
            self.assertTrue((lap["gap_to_leader"].iloc[1:] > 0).all())
            np.testing.assert_allclose(lap["interval"].cumsum(), lap["gap_to_leader"])

    def test_no_interaction_when_far_apart(self):
        self.assertFalse(self.laps["attack"].any())
        np.testing.assert_allclose(self.laps["lap_time"], self.laps["free_lap_time"])

    def test_default_grid(self):
        self.assertEqual(len(GRID), 19)
        self.assertEqual(len(set(GRID)), 19)
        self.assertEqual(RaceConfig().grid[0], "NOR")


def two_car_race(overtaking_lr, base_pace=None, total_laps=8, seed=0, strategies=None, grid=("AAA", "BBB")):
    """Short race with a slow car ahead (AAA) and a faster one behind (BBB)."""
    base_pace = base_pace or {"AAA": 81.0, "BBB": 80.0}
    config = RaceConfig(base_pace=base_pace, tyre_deg={"M": [0.0, 0.0], "H": [0.5, 0.0]}, overtaking_lr=overtaking_lr,
                        total_laps=total_laps, pit_loss=20.0, start_gap=0.5, min_gap=0.4, grid=grid)
    strategies = strategies or {driver: [("M", total_laps)] for driver in grid}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # estrategias de un solo compuesto
        return simulate_race(config, strategies, seed=seed)


def gap(result, lap, driver, ahead):
    laps = result.laps[result.laps["lap"] == lap].set_index("driver")
    return laps.loc[driver, "race_time"] - laps.loc[ahead, "race_time"]


class InteractionTests(unittest.TestCase):
    def test_held_up_when_overtaking_is_impossible(self):
        result = two_car_race([-50.0, 0.0])
        self.assertEqual(result.final_order, ("AAA", "BBB"))
        self.assertTrue(result.overtakes().empty)
        for lap in range(1, 9):
            self.assertAlmostEqual(gap(result, lap, "BBB", "AAA"), 0.4)
        # Pierde 1 s por vuelta detrás de AAA (0,9 s en la primera, que empieza a 0,5 s).
        bbb = result.laps[result.laps["driver"] == "BBB"].set_index("lap")
        self.assertAlmostEqual(bbb.loc[3, "lap_time"] - bbb.loc[3, "free_lap_time"], 1.0)

    def test_certain_overtake_never_on_lap_one(self):
        # P = 1 si el atacante es más rápido y 0 si es más lento.
        result = two_car_race([0.0, 50.0])
        overtakes = result.overtakes()
        self.assertEqual(overtakes[["lap", "attacker", "defender"]].values.tolist(), [[2, "BBB", "AAA"]])
        self.assertFalse(result.laps.loc[result.laps["lap"] == 1, "attack"].any())
        self.assertEqual(result.final_order, ("BBB", "AAA"))
        # Empieza 0,4 s detrás y es 1 s más rápido: acaba 0,6 s delante, sin frenar a AAA.
        self.assertAlmostEqual(gap(result, 2, "AAA", "BBB"), 0.6)

    def test_overtaken_car_drops_min_gap_behind(self):
        # Mismo ritmo y P = 1: el adelantado pierde tiempo hasta quedar min_gap por detrás.
        result = two_car_race([50.0, 0.0], base_pace={"AAA": 80.0, "BBB": 80.0}, total_laps=2)
        self.assertEqual(result.final_order, ("BBB", "AAA"))
        self.assertAlmostEqual(gap(result, 2, "AAA", "BBB"), 0.4)

    def test_same_seed_same_race(self):
        first = two_car_race([-1.0, 2.0], base_pace={"AAA": 80.5, "BBB": 80.0}, seed=7)
        second = two_car_race([-1.0, 2.0], base_pace={"AAA": 80.5, "BBB": 80.0}, seed=7)
        self.assertTrue(first.laps.equals(second.laps))

    def test_overtake_rate_matches_model(self):
        # Δ ritmo = 0,5 s y P = 1 / (1 + exp(-(-1 + 2·0,5))) = 0,5 en la vuelta 2.
        outcomes = []
        for seed in range(400):
            laps = two_car_race([-1.0, 2.0], base_pace={"AAA": 80.5, "BBB": 80.0}, total_laps=2, seed=seed).laps
            attack = laps[(laps["lap"] == 2) & (laps["driver"] == "BBB")].iloc[0]
            self.assertAlmostEqual(attack["probability"], 0.5)
            outcomes.append(attack["overtake"])
        self.assertAlmostEqual(np.mean(outcomes), 0.5, delta=0.07)

    def test_pitting_car_does_not_interact(self):
        strategies = {"AAA": [("M", 8)], "BBB": [("M", 3), ("H", 5)]}
        result = two_car_race([0.0, 50.0], strategies=strategies)
        bbb = result.laps[result.laps["driver"] == "BBB"].set_index("lap")
        self.assertTrue(bbb.loc[3, "pit"])
        self.assertFalse(bbb.loc[3, "attack"])
        self.assertAlmostEqual(bbb.loc[3, "lap_time"], bbb.loc[3, "free_lap_time"])

    def test_train_behind_slow_leader(self):
        result = two_car_race([-50.0, 0.0], base_pace={"AAA": 81.0, "BBB": 80.0, "CCC": 79.5},
                              grid=("AAA", "BBB", "CCC"))
        self.assertEqual(result.final_order, ("AAA", "BBB", "CCC"))
        self.assertAlmostEqual(gap(result, 8, "CCC", "AAA"), 0.8)


if __name__ == "__main__":
    unittest.main()
