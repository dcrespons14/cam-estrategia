import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from race_models.fe.analysis.mc_plots import plot_monte_carlo_dist, plot_monte_carlo_exp
from race_models.fe.config import RaceConfig
from race_models.fe.monte_carlo import MonteCarloResult, StrategyResult


class MonteCarloPlotTests(unittest.TestCase):
    def setUp(self):
        self.result = MonteCarloResult(13, (1, 2, 3, 4), (
            StrategyResult((3,), (1, 2, 2, 11), ((4,),) * 4),
            StrategyResult((10,), (3, 3, 12, 20), ((10,),) * 4),
        ), RaceConfig(), ())

    def tearDown(self):
        plt.close("all")

    def test_exact_probabilities_and_all_outcomes(self):
        axes = plot_monte_carlo_dist(self.result, [3, 10, 3])
        for ax in axes:
            self.assertEqual(len(ax.containers), 2)
            for bars in ax.containers:
                self.assertAlmostEqual(sum(bar.get_height() for bar in bars), 1)
        self.assertEqual([t.get_text() for t in axes[0].get_xticklabels()],
                         ["25", "18", "15", "12", "10", "8", "6", "4", "2", "1", "0"])
        self.assertEqual([b.get_height() for b in axes[0].containers[0]],
                         [.25, .5, 0, 0, 0, 0, 0, 0, 0, 0, .25])
        self.assertEqual(len(axes[1].containers[0]), 20)
        self.assertEqual(axes[1].containers[0][1].get_height(), .5)
        self.assertEqual(axes[1].containers[0][19].get_height(), 0)
        axes[0].figure.canvas.draw()

    def test_single_plan_and_actual_grouping(self):
        for selection in (4, (4,), [4]):
            axes = plot_monte_carlo_dist(self.result, selection, by_actual=True)
            self.assertEqual(len(axes[0].containers), 1)
        for selection in ([], 99):
            with self.assertRaises(ValueError):
                plot_monte_carlo_dist(self.result, selection)

    def test_multiple_activation_plan(self):
        result = MonteCarloResult(13, (1,), (
            StrategyResult((3, 10), (1,)),
            StrategyResult((5, 15), (20,)),
        ), RaceConfig(activations=2), ())
        axes = plot_monte_carlo_dist(result, [(3, 10), (5, 15)])
        self.assertEqual(axes[1].containers[0][0].get_height(), 1)
        self.assertEqual(axes[1].containers[1][-1].get_height(), 1)

    def test_expected_value_plot(self):
        axes = plot_monte_carlo_exp(self.result)
        self.assertTrue(axes[1].yaxis_inverted())
        self.assertEqual(list(axes[0].lines[0].get_ydata()),
                         [s.mean_points for s in self.result.strategies])
