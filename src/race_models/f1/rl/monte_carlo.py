"""
Tabular Monte Carlo control: the agent learns a table Q(state, action) with the average
reward of the races in which it took that action in that state.

After every race, all the (state, action) pairs of the race get its reward G:
    N(s, a) <- N(s, a) + 1
    Q(s, a) <- Q(s, a) + (G - Q(s, a)) / N(s, a)
which is the running average of G.

To explore, the agent uses UCB (upper confidence bound): it first tries every action of
a state once, and then it chooses the action with the best
    Q(s, a) + c * sqrt(ln N(s) / N(s, a))
where N(s) is the number of times it has decided in state s. The bonus is large for the
actions tried only a few times, so a stint that went badly by bad luck is tried again,
and it gets smaller as the agent gathers races. Nothing depends on the total number of
races: training 30,000 races is the same as training 20,000 and then 10,000 more.
"""
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .env import State, StrategyEnv


class MonteCarloAgent:
    """Tabular Monte Carlo control with UCB exploration (`exploration` is the constant c, in points)."""

    def __init__(self, seed: int | None = None, exploration: float = 10.0):
        self.q: dict[tuple[State, tuple], float] = {}  # (estado, acción) -> recompensa media
        self.n: dict[tuple[State, tuple], int] = {}    # (estado, acción) -> carreras en las que se probó
        self.tried: dict[State, set] = {}              # estado -> acciones probadas
        self.exploration = exploration
        self.rng = np.random.default_rng(seed)

    def best_action(self, state: State, actions: list):
        """Action with the best average reward among the ones already tried (the first one if none)."""
        tried = [action for action in actions if action in self.tried.get(state, ())]
        if not tried:
            return actions[0]
        return max(tried, key=lambda action: self.q[state, action])

    def choose_action(self, state: State, actions: list):
        """UCB: an untried action if there is any; otherwise the best Q plus the exploration bonus."""
        tried = self.tried.get(state, set())
        untried = [action for action in actions if action not in tried]
        if untried:
            return untried[self.rng.integers(len(untried))]
        log_decisions = np.log(sum(self.n[state, action] for action in actions))
        return max(actions, key=lambda action: self.q[state, action]
                   + self.exploration * np.sqrt(log_decisions / self.n[state, action]))

    def play(self, env: StrategyEnv, explore: bool = False, seed: int | None = None):
        """
        Run one race. With explore=True it chooses with UCB (training); otherwise it always
        takes the best action of the table. Returns the reward and the (state, action) pairs.
        """
        state, visited, done = env.reset(seed), [], False
        while not done:
            actions = env.legal_actions()
            action = self.choose_action(state, actions) if explore else self.best_action(state, actions)
            visited.append((state, action))
            state, reward, done = env.step(action)
        return reward, visited

    def update(self, visited: list, reward: float) -> None:
        """Add the reward of a race to the average of every (state, action) of the race."""
        for key in visited:
            self.add_to_average(key, reward)

    def add_to_average(self, key: tuple, target: float) -> None:
        """Q(s, a) <- Q(s, a) + (target - Q(s, a)) / N(s, a): the running average of the targets."""
        self.n[key] = self.n.get(key, 0) + 1
        q = self.q.get(key, 0.0)
        self.q[key] = q + (target - q) / self.n[key]
        state, action = key
        self.tried.setdefault(state, set()).add(action)

    def learned_strategy(self, env: StrategyEnv, seeds) -> tuple[str, float]:
        """Strategy the agent would choose now (without exploring) and its average reward in `seeds`."""
        rewards = [self.play(env, explore=False, seed=seed)[0] for seed in seeds]
        return env.strategy_name(), float(np.mean(rewards))

    def train(
        self,
        env: StrategyEnv,
        episodes: int,
        seed: int = 0,
        check_every: int = 1_000,
        check_seeds=range(300_000, 300_050),
        progress: bool = False,
    ) -> pd.DataFrame:
        """
        Learn from `episodes` races. Race `i` uses seed `seed + i`, so the training is
        repeatable. With progress=True, it shows a progress bar.

        Every `check_every` races it checks the strategy learned so far: it runs it without
        exploring in the races `check_seeds` (always the same ones, not used for learning).
        When the learned strategy stops changing, the training has converged.

        Returns one row per race: episode, reward, final position and strategy of the driver,
        and the last check (learned strategy and its average points).
        """
        history, learned, learned_points = [], None, np.nan
        for episode in tqdm(range(episodes), disable=not progress, desc="Entrenamiento"):
            reward, visited = self.play(env, explore=True, seed=seed + episode)
            self.update(visited, reward)
            row = {"episode": episode, "reward": reward, "position": env.position(), "strategy": env.strategy_name()}
            if (episode + 1) % check_every == 0:
                learned, learned_points = self.learned_strategy(env, check_seeds)
            history.append({**row, "learned": learned, "learned_points": learned_points})
        return pd.DataFrame(history)
