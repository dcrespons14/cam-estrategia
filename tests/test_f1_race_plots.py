import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pandas as pd

from race_analysis.ingestion.openf1 import RaceData
from race_analysis.ingestion.race_history import real_race_result
from race_models.f1.analysis.race_plots import (plot_base_pace, plot_positions, plot_race_trace,
                                                plot_time_lost, plot_tyre_model, plot_tyre_strategies)
from race_models.f1.config import RaceConfig
from race_models.f1.engine.simulator import simulate_race
from race_models.f1.models import RaceModel

MODEL = RaceModel(
    base_pace={"NOR": 80.0, "VER": 80.2, "XXX": 80.6},
    tyre_deg={"S": [-0.5, 0.08], "M": [0.0, 0.05], "H": [0.2, 0.03]},
    overtaking_lr=[-2.9, 2.4],
)
CONFIG = RaceConfig(base_pace=MODEL.base_pace, tyre_deg=MODEL.tyre_deg, overtaking_lr=MODEL.overtaking_lr,
                    total_laps=20, pit_loss=20.0, grid=("XXX", "VER", "NOR"))
STRATEGIES = {"XXX": [("M", 10), ("H", 10)], "VER": [("S", 8), ("M", 12)], "NOR": [("S", 6), ("M", 8), ("S", 6)]}


class RacePlotTests(unittest.TestCase):
    def setUp(self):
        self.result = simulate_race(CONFIG, STRATEGIES, seed=1)

    def tearDown(self):
        plt.close("all")

    def test_base_pace_fastest_on_top(self):
        ax = plot_base_pace(MODEL.base_pace)
        self.assertEqual([label.get_text() for label in ax.get_yticklabels()], ["NOR", "VER", "XXX"])
        self.assertAlmostEqual(ax.patches[0].get_width(), 0.0)
        self.assertAlmostEqual(ax.patches[2].get_width(), 0.6)

    def test_tyre_model(self):
        ax = plot_tyre_model(MODEL.tyre_deg, max_life=30)
        self.assertEqual(len(ax.get_lines()), 3)

    def test_positions_start_on_the_grid(self):
        ax = plot_positions(self.result)
        lines = {line.get_label(): line for line in ax.get_lines()}
        self.assertEqual(set(lines), {"NOR", "VER", "XXX"})
        self.assertEqual(lines["NOR"].get_ydata()[0], 3)
        self.assertEqual(len(lines["NOR"].get_xdata()), CONFIG.total_laps + 1)

    def test_gaps_to_average_race_pace(self):
        ax = plot_race_trace(self.result)
        lines = {line.get_label(): line for line in ax.get_lines() if not line.get_label().startswith("_")}
        self.assertEqual(set(lines), {"NOR", "VER", "XXX"})
        # Referencia: la media de todas las vueltas de todos los coches.
        average_lap = self.result.laps["lap_time"].mean()
        nor = self.result.laps[self.result.laps["driver"] == "NOR"].sort_values("lap")
        self.assertAlmostEqual(lines["NOR"].get_ydata()[-1], 20 * average_lap - nor["race_time"].iloc[-1])
        # Empieza en la vuelta 0 con el retraso de la parrilla: NOR sale tercero.
        self.assertEqual(lines["NOR"].get_xdata()[0], 0)
        self.assertAlmostEqual(lines["NOR"].get_ydata()[0], -2 * CONFIG.start_gap)
        # Un punto de neumático en la salida y otro por parada: 2 + 2 + 3.
        self.assertEqual(sum(len(points.get_offsets()) for points in ax.collections), 7)
        self.assertEqual(ax.get_ylabel(), "Diferencia con el ritmo medio (s)")

    def test_race_trace_reference_is_the_selected_cars(self):
        ax = plot_race_trace(self.result, drivers=["VER"])
        lines = [line for line in ax.get_lines() if not line.get_label().startswith("_")]
        self.assertEqual([line.get_label() for line in lines], ["VER"])
        # Con un solo coche, la referencia es su propio ritmo medio: termina donde empezó.
        self.assertAlmostEqual(lines[0].get_ydata()[-1], lines[0].get_ydata()[0])

    def test_positions_tyre_dots_without_overtake_markers(self):
        ax = plot_positions(self.result)
        # Un punto en la salida y otro por parada, sin triángulos: 2 + 2 + 3.
        self.assertEqual(sum(len(points.get_offsets()) for points in ax.collections), 7)

    def test_strategies_cover_every_lap(self):
        ax = plot_tyre_strategies(self.result)
        bars = ax.patches
        # Siete stints en total, y cada coche suma las 20 vueltas.
        self.assertEqual(len(bars), 7)
        self.assertAlmostEqual(sum(bar.get_width() for bar in bars), 3 * CONFIG.total_laps)

    def test_time_lost(self):
        ax = plot_time_lost(self.result)
        self.assertEqual(len(ax.patches), 3)
        self.assertTrue(all(bar.get_width() >= 0 for bar in ax.patches))


class RealRaceTests(unittest.TestCase):
    def setUp(self):
        start = pd.Timestamp("2025-10-26T20:00:00Z")
        # Dos coches y cuatro vueltas: 1 sale delante, 2 para en la vuelta 2 y le adelanta en la 3.
        times = {1: [90.0, 80.0, 80.0, 80.0], 2: [90.5, 79.0, 79.0, 79.0]}
        rows = []
        for driver, lap_times in times.items():
            clock = start
            for lap, lap_time in enumerate(lap_times, start=1):
                rows.append({"driver_number": driver, "lap_number": lap, "date_start": clock.isoformat(),
                             "lap_duration": lap_time})
                clock += pd.Timedelta(seconds=lap_time)
        stints = pd.DataFrame([
            {"driver_number": 1, "stint_number": 1, "compound": "MEDIUM", "lap_start": 1, "lap_end": 4, "tyre_age_at_start": 0},
            {"driver_number": 2, "stint_number": 1, "compound": "SOFT", "lap_start": 1, "lap_end": 2, "tyre_age_at_start": 3},
            {"driver_number": 2, "stint_number": 2, "compound": "HARD", "lap_start": 3, "lap_end": 4, "tyre_age_at_start": 0},
        ])
        race_control = pd.DataFrame({
            "date": [start + pd.Timedelta(seconds=250), start + pd.Timedelta(seconds=300)],
            "lap_number": [4, 4], "message": ["VIRTUAL SAFETY CAR DEPLOYED", "VIRTUAL SAFETY CAR ENDING"],
        })
        race = RaceData(2025, "Test", 1, 4, pd.DataFrame(rows), stints, race_control)
        positions = pd.DataFrame({"driver_number": [1, 2], "position": [1, 2], "date": [start, start]})
        attacks = pd.DataFrame({"lap_number": [3], "attacker": [2], "overtake": [True]})
        self.result = real_race_result(race, positions, {1: "AAA", 2: "BBB"}, attacks)

    def tearDown(self):
        plt.close("all")

    def test_history(self):
        laps = self.result.laps.set_index(["driver", "lap"])
        self.assertEqual(self.result.race_config.grid, ("AAA", "BBB"))
        self.assertEqual(self.result.final_order, ("BBB", "AAA"))
        self.assertAlmostEqual(laps.loc[("BBB", 4), "race_time"], 327.5)
        self.assertEqual((laps.loc[("BBB", 1), "compound"], laps.loc[("BBB", 1), "tyre_life"]), ("S", 4))
        self.assertTrue(laps.loc[("BBB", 2), "pit"])
        self.assertFalse(laps.loc[("BBB", 4), "pit"])
        self.assertTrue(laps.loc[("BBB", 3), "overtake"])
        self.assertEqual(laps.loc[("BBB", 4), "position"], 1)

    def test_neutralised_laps(self):
        by_lap = self.result.laps.groupby("lap")["neutralisation"].first()
        self.assertEqual(by_lap.tolist(), ["", "", "", "VSC"])

    def test_plots_work_with_the_real_race(self):
        # La banda del VSC en la vuelta 4 es el único rectángulo de estas dos gráficas.
        self.assertEqual(len(plot_positions(self.result).patches), 1)
        self.assertEqual(len(plot_race_trace(self.result).patches), 1)
        self.assertEqual(len(plot_tyre_strategies(self.result).patches), 3)

    def test_simulated_race_has_no_bands(self):
        result = simulate_race(CONFIG, STRATEGIES, seed=1)
        self.assertEqual(len(plot_positions(result).patches), 0)


if __name__ == "__main__":
    unittest.main()
