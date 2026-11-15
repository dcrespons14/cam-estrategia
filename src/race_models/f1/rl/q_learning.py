"""
Tabular Q-learning: the same table and the same running average as Monte Carlo, but every
decision is valued with the best continuation known so far instead of with the reward of
the race:
    target = G                       for the last stint of the race
    target = max over a' of Q(s', a') for the others, where s' is the state after the stint
    Q(s, a) <- Q(s, a) + (target - Q(s, a)) / N(s, a)

The difference matters while the agent explores. If a good first stint is followed by an
exploratory (bad) second stint, Monte Carlo blames the first stint for the bad result;
Q-learning values it with the best second stint it knows. The exploration (UCB) is the same.
"""
from .monte_carlo import MonteCarloAgent


class QLearningAgent(MonteCarloAgent):
    """Tabular Q-learning with UCB exploration (same interface as MonteCarloAgent)."""

    def update(self, visited: list, reward: float) -> None:
        """Update from the last stint of the race to the first, so the reward goes back in one race."""
        target = reward
        for index in reversed(range(len(visited))):
            if index < len(visited) - 1:
                next_state = visited[index + 1][0]
                target = max(self.q[next_state, action] for action in self.tried[next_state])
            self.add_to_average(visited[index], target)
