import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from race_models.f1.analysis.rl_plots import plot_learning_curve, plot_q_values
from race_models.f1.config import RaceConfig
from race_models.f1.engine.simulator import simulate_strategy
from race_models.f1.rl.env import NO_TWO_COMPOUNDS_PENALTY, POINTS, State, StrategyEnv
from race_models.f1.rl.monte_carlo import MonteCarloAgent
from race_models.f1.rl.q_learning import QLearningAgent

TYRES = {"S": [-0.5, 0.15], "M": [0.0, 0.08], "H": [0.4, 0.05]}
# Un solo coche: siempre gana, así que solo puede perder puntos por la penalización.
ALONE = RaceConfig(base_pace={"AAA": 80.0}, tyre_deg=TYRES, overtaking_lr=[-3.0, 2.9], total_laps=12, grid=("AAA",))
# Coches juntos: hay ataques y adelantamientos, así que el azar cuenta.
CONFIG = RaceConfig(base_pace={"AAA": 80.0, "BBB": 79.9, "CCC": 80.2}, tyre_deg=TYRES,
                    overtaking_lr=[-3.0, 2.9], total_laps=20, pit_loss=20.0, grid=("AAA", "BBB", "CCC"))
STRATEGIES = {
    "AAA": [("M", 10), ("H", 10)],
    "BBB": [("S", 8), ("M", 12)],
    "CCC": [("H", 12), ("S", 8)],
}


class StrategyEnvTests(unittest.TestCase):
    def test_same_race_as_the_simulator(self):
        env = StrategyEnv(CONFIG, STRATEGIES, "AAA")
        for seed in range(5):
            env.run_strategy([("S", 6), ("M", 7), ("H", 7)], seed)
            expected = simulate_strategy(CONFIG, STRATEGIES, "AAA", "S", [("M", 6), ("H", 13)], seed=seed)
            columns = ["lap", "driver", "race_time", "position", "pit", "compound", "tyre_life"]
            self.assertTrue(env.result().laps[columns].equals(expected.laps[columns]))
            self.assertEqual(env.result().final_order, expected.final_order)
        self.assertEqual(env.strategy_name(), "S - M6 - H13")

    def test_states(self):
        env = StrategyEnv(CONFIG, STRATEGIES, "AAA")
        self.assertEqual(env.reset(), State(lap=1, compounds_used="", stops=0))
        state, reward, done = env.step(("M", 8))
        self.assertEqual((state, reward, done), (State(lap=9, compounds_used="M", stops=1), 0.0, False))
        state, _, _ = env.step(("S", 6))
        self.assertEqual(state, State(lap=15, compounds_used="SM", stops=2))
        # Misma vuelta y compuestos, pero una parada menos: es otro estado.
        env.reset()
        self.assertEqual(env.step(("S", 14))[0], State(lap=15, compounds_used="S", stops=1))
        env.reset()
        env.step(("S", 8))
        self.assertEqual(env.step(("S", 6))[0], State(lap=15, compounds_used="S", stops=2))
        state, _, done = env.step(("M", 6))
        self.assertEqual((state.stops, done), (2, True))
        self.assertEqual(repr(state), "State(lap=21, compounds_used='SM', stops=2)")
        positions = StrategyEnv(CONFIG, STRATEGIES, "AAA", position_in_state=True)
        self.assertIsNone(positions.reset().position)
        state = positions.step(("M", 8))[0]
        self.assertIn(state.position, [1, 2, 3])
        self.assertEqual(repr(state), f"State(lap=9, compounds_used='M', stops=1, position={state.position})")

    def test_legal_actions(self):
        env = StrategyEnv(CONFIG, STRATEGIES, "AAA", min_stint=5, max_stops=1)
        env.reset()
        actions = env.legal_actions()
        # Stints de 5 a 15 vueltas (deja al menos 5 para el siguiente) o hasta el final (20).
        self.assertEqual(sorted({laps for _, laps in actions}), [*range(5, 16), 20])
        self.assertEqual({compound for compound, _ in actions}, {"S", "M", "H"})
        env.step(("M", 12))
        # Ya no quedan paradas: solo se puede ir hasta el final.
        self.assertEqual(env.legal_actions(), [("S", 8), ("M", 8), ("H", 8)])
        with self.assertRaisesRegex(ValueError, "no permitido"):
            env.step(("S", 5))

    def test_reward_is_points_or_penalty(self):
        env = StrategyEnv(CONFIG, STRATEGIES, "AAA")
        reward = env.run_strategy([("M", 10), ("H", 10)], seed=0)
        self.assertEqual(reward, POINTS[env.position()])
        self.assertEqual(env.run_strategy([("M", 20)], seed=0), NO_TWO_COMPOUNDS_PENALTY)
        self.assertEqual(env.run_strategy([("M", 10), ("M", 10)], seed=0), NO_TWO_COMPOUNDS_PENALTY)
        with self.assertRaisesRegex(ValueError, "suman 10 vueltas"):
            env.run_strategy([("M", 10)])


class MonteCarloAgentTests(unittest.TestCase):
    def test_update_is_the_average(self):
        agent = MonteCarloAgent(seed=0)
        key = ("estado", ("M", 10))
        for reward in [10, 4, 7]:
            agent.update([key], reward)
        self.assertEqual(agent.n[key], 3)
        self.assertAlmostEqual(agent.q[key], 7.0)

    def test_best_action_among_the_tried_ones(self):
        agent = MonteCarloAgent(seed=0)
        actions = [("S", 10), ("M", 10), ("H", 10)]
        agent.update([("estado", ("S", 10))], 2.0)
        agent.update([("estado", ("H", 10))], 5.0)
        self.assertEqual(agent.best_action("estado", actions), ("H", 10))
        self.assertEqual(agent.best_action("otro", actions), ("S", 10))

    def test_ucb_tries_everything_and_then_the_bonus(self):
        agent = MonteCarloAgent(seed=0, exploration=10.0)
        actions = [("S", 10), ("M", 10)]
        first = agent.choose_action("estado", actions)
        agent.update([("estado", first)], 5.0)
        # La que no ha probado va antes que la que ya conoce.
        second = agent.choose_action("estado", actions)
        self.assertNotEqual(first, second)
        agent.update([("estado", second)], 6.0)
        for _ in range(20):
            agent.update([("estado", second)], 6.0)
        # La mejor tiene 21 carreras y la otra solo 1: el bonus hace que vuelva a probar la otra.
        self.assertEqual(agent.choose_action("estado", actions), first)
        agent.exploration = 0.0
        self.assertEqual(agent.choose_action("estado", actions), second)

    def test_learns_to_use_two_compounds(self):
        env = StrategyEnv(ALONE, {"AAA": [("M", 6), ("H", 6)]}, "AAA")
        for agent in [MonteCarloAgent(seed=0), QLearningAgent(seed=0)]:
            history = agent.train(env, episodes=300, check_every=100, check_seeds=range(3))
            self.assertEqual(list(history.columns),
                             ["episode", "reward", "position", "strategy", "learned", "learned_points"])
            self.assertEqual(history["learned_points"].iloc[-1], POINTS[1])
            reward, _ = agent.play(env, seed=1)
            self.assertEqual(reward, POINTS[1])

    def test_training_is_repeatable_and_does_not_depend_on_its_length(self):
        env = StrategyEnv(CONFIG, STRATEGIES, "AAA")
        short = QLearningAgent(seed=0).train(env, episodes=100, check_every=50, check_seeds=range(2))
        long = QLearningAgent(seed=0).train(env, episodes=150, check_every=50, check_seeds=range(2))
        self.assertTrue(short.equals(long.head(100)))


class QLearningAgentTests(unittest.TestCase):
    def test_first_stint_valued_with_the_best_continuation(self):
        agent = QLearningAgent(seed=0)
        first, second = ("salida", ("M", 6)), ("parada", ("H", 6))
        agent.update([first, second], 25.0)
        # Una segunda parte mala (exploración): Monte Carlo bajaría la primera decisión a 0.
        agent.update([first, ("parada", ("M", 6))], NO_TWO_COMPOUNDS_PENALTY)
        self.assertEqual(agent.q[second], 25.0)
        self.assertEqual(agent.q["parada", ("M", 6)], NO_TWO_COMPOUNDS_PENALTY)
        self.assertEqual(agent.q[first], 25.0)
        self.assertEqual(agent.n[first], 2)


class RLPlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_plots(self):
        env = StrategyEnv(ALONE, {"AAA": [("M", 6), ("H", 6)]}, "AAA")
        agent = QLearningAgent(seed=0)
        history = agent.train(env, episodes=100, check_every=50, check_seeds=range(2))
        plot_learning_curve(history, window=20, references={"Referencia": 10.0})
        plot_q_values(agent, env.reset())
        with self.assertRaisesRegex(ValueError, "no ha probado"):
            plot_q_values(agent, State(lap=99, compounds_used=""))


if __name__ == "__main__":
    unittest.main()
