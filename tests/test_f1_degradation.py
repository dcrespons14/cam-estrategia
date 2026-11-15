import unittest

import numpy as np
import pandas as pd

from race_analysis.tyre_deg.degradation import compare_models, fit, summary_by_group, usable_laps
from race_analysis.ingestion.laps import clean_data, neutralised_laps, slow_field_laps
from race_analysis.ingestion.openf1 import RaceData


def synthetic_laps(shape, stints=6, length=25, noise=0.0, seed=0):
    """Stints of the same compound with different pace offsets and a common degradation shape."""
    rng = np.random.default_rng(seed)
    rows = []
    for stint in range(stints):
        start_life = stint % 3  # 0: vuelta de salida de boxes
        for life in range(start_life, start_life + length):
            rows.append({"stint_id": f"s{stint}", "tyre_life": life, "reason": "", "lap_number": life,
                         "fuel_corrected": 80 + 0.4 * stint + shape(life) + rng.normal(0, noise)})
    return pd.DataFrame(rows)


def phases_shape(life):
    warm_up = 0.3 * (2 - life) if life < 2 else 0  # vueltas 0 y 1
    cliff = 0.4 * (life - 20) if life > 20 else 0
    return warm_up + 0.05 * (life - 2) + cliff


class DegradationModelTests(unittest.TestCase):
    def test_linear_recovers_slope_and_offsets(self):
        laps = synthetic_laps(lambda life: 0.08 * (life - 1))
        result = fit(laps, "lineal")
        self.assertAlmostEqual(result.coefficients[0], 0.08, places=6)
        self.assertAlmostEqual(result.stint_offsets["s1"] - result.stint_offsets["s0"], 0.4, places=6)
        self.assertLess(result.rmse, 1e-9)

    def test_polynomial_recovers_curvature(self):
        laps = synthetic_laps(lambda life: 0.02 * (life - 1) + 0.004 * (life - 1) ** 2)
        result = fit(laps, "polinómico", degree=2)
        np.testing.assert_allclose(result.coefficients, (0.02, 0.004), atol=1e-8)
        self.assertAlmostEqual(float(result.delta([1])[0]), 0.0)

    def test_phases_recovers_breakpoints_and_slopes(self):
        result = fit(synthetic_laps(phases_shape, stints=24, noise=0.05), "por fases")
        self.assertEqual(result.breakpoints, (2, 20))
        self.assertEqual([phase.name for phase in result.phases], ["Calentamiento", "Estable", "Caída"])
        self.assertAlmostEqual(result.params["pendiente calentamiento (s/vuelta)"], -0.25, delta=0.03)
        self.assertAlmostEqual(result.params["pendiente estable (s/vuelta)"], 0.05, delta=0.01)
        self.assertAlmostEqual(result.params["pendiente caída (s/vuelta)"], 0.45, delta=0.03)

    def test_phases_without_phases_is_linear(self):
        laps = synthetic_laps(lambda life: 0.06 * (life - 1), stints=12, noise=0.3, seed=1)
        result = fit(laps, "por fases")
        self.assertEqual(result.breakpoints, (None, None))
        self.assertEqual([phase.name for phase in result.phases], ["Estable"])
        self.assertAlmostEqual(result.coefficients[0], fit(laps, "lineal").coefficients[0])

    def test_phases_only_warm_up(self):
        shape = lambda life: (0.4 * (1 - life) if life < 1 else 0) + 0.05 * life  # noqa: E731 - solo la vuelta de salida
        result = fit(synthetic_laps(shape, stints=48, noise=0.05, seed=2), "por fases")
        self.assertEqual(result.breakpoints, (1, None))
        self.assertLess(result.phases[0].slope, 0)

    def test_validation_penalises_needless_complexity(self):
        laps = synthetic_laps(lambda life: 0.06 * (life - 1), noise=0.15, seed=3)
        table, _ = compare_models(laps, models=("lineal", "polinómico"), degree=6)
        errors = table.set_index("Modelo")["RMSE validación (s)"]
        fit_errors = table.set_index("Modelo")["RMSE ajuste (s)"]
        self.assertLess(fit_errors["polinómico"], fit_errors["lineal"])
        self.assertLess(errors["lineal"], errors["polinómico"])

    def test_short_stints_are_dropped_from_summaries(self):
        laps = synthetic_laps(lambda life: 0.1 * (life - 1), stints=4, length=8)
        laps = pd.concat([laps, synthetic_laps(lambda life: 0.1 * life, stints=1, length=3).assign(stint_id="short")])
        laps["year"], laps["compound"] = 2024, "SOFT"
        self.assertNotIn("short", set(usable_laps(laps)["stint_id"]))
        summary = summary_by_group(laps)
        self.assertEqual(summary.loc[0, "Stints"], 4)
        self.assertAlmostEqual(summary.loc[0, "Degradación (s/vuelta)"], 0.1, places=6)


class LapPreparationTests(unittest.TestCase):
    START = pd.Timestamp("2024-06-01T13:00:00Z")

    def race(self):
        # El coche 1 lidera; el coche 2 va una vuelta por detrás (doblado).
        laps = pd.DataFrame([
            {"driver_number": driver, "lap_number": lap, "lap_duration": 80.0 + (3 if lap == 4 else 0),
             "is_pit_out_lap": lap == 7,
             "date_start": (self.START + pd.Timedelta(seconds=80 * (lap - 1 + delay))).isoformat()}
            for driver, delay in ((1, 0), (2, 1)) for lap in range(1, 13)
        ])
        stints = pd.DataFrame([
            {"driver_number": driver, "stint_number": stint, "lap_start": start, "lap_end": end,
             "compound": compound, "tyre_age_at_start": age}
            for driver in (1, 2)
            for stint, start, end, compound, age in ((1, 1, 6, "SOFT", 2), (2, 7, 12, "HARD", 0))
        ])
        # VSC durante la vuelta 9 del líder (entre los segundos 30 y 70 de esa vuelta).
        lap_9 = self.START + pd.Timedelta(seconds=80 * 8)
        control = pd.DataFrame([
            {"date": (lap_9 + pd.Timedelta(seconds=30)).isoformat(), "lap_number": 9, "category": "SafetyCar",
             "flag": None, "scope": None, "message": "VIRTUAL SAFETY CAR DEPLOYED"},
            {"date": (lap_9 + pd.Timedelta(seconds=60)).isoformat(), "lap_number": 9, "category": "SafetyCar",
             "flag": None, "scope": None, "message": "VIRTUAL SAFETY CAR ENDING"},
            {"date": (lap_9 + pd.Timedelta(seconds=70)).isoformat(), "lap_number": 9, "category": "Flag",
             "flag": "CLEAR", "scope": "Track", "message": "TRACK CLEAR"},
        ])
        return RaceData(2024, "Test", 1, 12, laps, stints, control)

    def test_reasons_tyre_life_and_fuel(self):
        all_laps = clean_data(self.race())
        data = all_laps[all_laps["driver_number"] == 1].set_index("lap_number")
        self.assertEqual(data.loc[1, "reason"], "primera vuelta")
        self.assertEqual(data.loc[6, "reason"], "entrada a boxes")
        self.assertEqual(data.loc[7, "reason"], "salida de boxes")
        self.assertEqual(data.loc[9, "reason"], "neutralización")
        self.assertEqual(data.loc[4, "reason"], "vuelta lenta")
        self.assertEqual(data.loc[5, "reason"], "")
        self.assertEqual(data.loc[10, "reason"], "relanzamiento")
        self.assertEqual(data.loc[11, "reason"], "relanzamiento")
        self.assertEqual(data.loc[12, "reason"], "")
        self.assertEqual(data.loc[3, "reason"], "")
        self.assertEqual(data.loc[2, "tyre_life"], 3)
        self.assertEqual(data.loc[7, "tyre_life"], 0)  # vuelta de salida de boxes
        self.assertEqual(data.loc[8, "tyre_life"], 1)  # primera vuelta lanzada
        # Vueltas de combustible que quedan para corregir su efecto en el cuaderno: 12 - 2.
        self.assertEqual(data.loc[2, "laps_remaining"], 10)

    def test_lapped_car_under_vsc_is_neutralised_by_time(self):
        all_laps = clean_data(self.race())
        lapped = all_laps[all_laps["driver_number"] == 2].set_index("lap_number")
        # El VSC llega en la vuelta 9 del líder, que para el coche doblado es su vuelta 8.
        self.assertEqual(lapped.loc[8, "reason"], "neutralización")
        self.assertEqual(lapped.loc[9, "reason"], "relanzamiento")
        self.assertEqual(lapped.loc[11, "reason"], "")

    def test_out_lap_is_corrected_and_kept(self):
        rows = []
        for driver in (1, 2, 3):
            for lap in range(1, 16):
                cold = 1.02 if lap == 8 else 1.0          # vuelta de salida: neumático frío, un 2 % más lenta
                pit_lane = 20.0 if lap == 8 else 0.0      # tiempo del pit lane, en el sector 2
                rows.append({"driver_number": driver, "lap_number": lap, "is_pit_out_lap": lap == 8,
                             "duration_sector_1": 25.0 * cold, "duration_sector_2": 30.0 * cold + pit_lane,
                             "duration_sector_3": 25.0 * cold})
        laps = pd.DataFrame(rows)
        laps["lap_duration"] = laps[["duration_sector_1", "duration_sector_2", "duration_sector_3"]].sum(axis=1)
        stints = pd.DataFrame([
            {"driver_number": driver, "stint_number": stint, "lap_start": start, "lap_end": end,
             "compound": "MEDIUM", "tyre_age_at_start": 0}
            for driver in (1, 2, 3) for stint, start, end in ((1, 1, 7), (2, 8, 15))
        ])
        race = RaceData(2024, "Test", 1, 15, laps, stints, pd.DataFrame(columns=["date", "lap_number", "message"]))
        data = clean_data(race)
        out = data[data["lap_number"] == 8]
        self.assertTrue((out["reason"] == "").all())
        self.assertTrue((out["tyre_life"] == 0).all())
        np.testing.assert_allclose(out["lap_time"], 80.0 * 1.02)
        np.testing.assert_allclose(out["pit_exit_loss"], 20.0)

    def test_safety_car_period(self):
        control = pd.DataFrame([
            {"date": "1", "lap_number": 55, "message": "SAFETY CAR DEPLOYED"},
            {"date": "2", "lap_number": 58, "message": "LAPPED CARS MAY NOW OVERTAKE THE SAFETY CAR"},
            {"date": "3", "lap_number": 60, "message": "SAFETY CAR IN THIS LAP"},
        ])
        self.assertEqual(neutralised_laps(control), set(range(55, 62)))

    def test_whole_field_slow_lap_is_neutralised(self):
        laps = pd.DataFrame([
            {"driver_number": driver, "lap_number": lap, "lap_duration": 80.0 + driver * 0.3 + (25 if lap == 6 else 0)}
            for driver in range(1, 11) for lap in range(1, 21)
        ])
        self.assertEqual(slow_field_laps(laps), {6, 7})


class TrackEvolutionPlotTests(unittest.TestCase):
    def test_one_line_per_year_with_the_fitted_evolution(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from race_analysis.tyre_deg.degradation_plots import plot_track_evolution
        from race_analysis.tyre_deg.pace import fit_pooled_race_pace

        evolution = {2024: 0.01, 2025: 0.004}
        rows = []
        for year in evolution:
            # Cada coche usa los compuestos en otro orden; si no, la evolución de la pista no se
            # podría separar de los compuestos.
            for driver, base, order in ((1, 80.0, ("SOFT", "MEDIUM", "HARD")), (2, 80.5, ("HARD", "MEDIUM", "SOFT"))):
                for stint, compound in enumerate(order):
                    for life in range(1, 13):
                        lap = stint * 12 + life
                        rows.append({"year": year, "driver_number": driver, "stint_id": f"{year}-{driver}-{stint}",
                                     "compound": compound, "tyre_life": life, "reason": "", "lap_number": lap,
                                     "fuel_corrected": base + {"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.3}[compound]
                                     + 0.05 * (life - 1) + evolution[year] * lap})
        laps = pd.DataFrame(rows)
        ax = plot_track_evolution(laps, fit_pooled_race_pace(laps), min_laps=1)
        fitted = [line for line in ax.get_lines() if line.get_label().startswith("20")]
        self.assertEqual([line.get_label()[:4] for line in fitted], ["2024", "2025"])
        # Sin ruido, los puntos caen justo sobre la recta: 0,01 s por vuelta en la vuelta 36.
        self.assertAlmostEqual(fitted[0].get_ydata()[35], 0.36)
        plt.close("all")


if __name__ == "__main__":
    unittest.main()
