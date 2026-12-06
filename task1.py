"""Shared finite binomial-market MDP for MH6832 Assignment 1."""

from dataclasses import dataclass
from itertools import product
import numpy as np


@dataclass
class Market:
    low: int = 90
    high: int = 110
    x0: int = 100
    alpha: float = 0.02
    gamma: float = 0.95

    def __post_init__(self):
        assert 0 < self.low < self.x0 < self.high
        self.grid = np.arange(self.low, self.high, dtype=int)
        self.prob_up = np.arange(41, 53, dtype=float) / 100
        self.up = np.tile([.10, .12, .14, .16], 3)
        self.down = np.tile([-.06, -.08, -.10, -.07], 3)
        self.names = np.array(["A", "B", "C", "D"])
        self.portfolios = np.array([
            [4,3,3,2,4,3,2,2,2,2,2,1],
            [0,0,5,5,5,5,5,5,5,5,5,5],
            [8,8,8,8,8,8,8,8,6,0,0,0],
            [0,0,0,0,10,10,10,10,10,15,15,20],
        ])
        self.budgets = self.portfolios.sum(axis=1)
        self.n = len(self.grid)
        self.low_state, self.high_state = self.n, self.n + 1
        self.feasible = [np.flatnonzero(self.budgets <= x) for x in self.grid]
        self.pairs = [(s, int(a)) for s in range(self.n) for a in self.feasible[s]]
        bits = np.array(list(product([0, 1], repeat=12)), dtype=bool)
        returns = np.where(bits, self.up, self.down)
        self.outcome_prob = np.prod(np.where(bits, self.prob_up, 1-self.prob_up), axis=1)
        assert np.isclose(self.outcome_prob.sum(), 1)
        self.gains = returns @ self.portfolios.T  # outcomes x actions
        self.transition = np.zeros((self.n, 4, self.n))
        self.reward = np.zeros((self.n, 4))
        for s, x in enumerate(self.grid):
            for a in self.feasible[s]:
                y = np.round(x + self.gains[:, a], 2)
                next_state = np.floor(y + 1e-10).astype(int) - self.low
                continuing = (y >= self.low) & (y < self.high)
                np.add.at(self.transition[s, a], next_state[continuing], self.outcome_prob[continuing])
                self.reward[s, a] = self.outcome_prob @ (1 - np.exp(-self.alpha*y))

    def mean_variance(self, action: int):
        a = self.portfolios[action]
        mean = np.sum(a * (self.prob_up*self.up + (1-self.prob_up)*self.down))
        variance = np.sum(a*a*self.prob_up*(1-self.prob_up)*(self.up-self.down)**2)
        return float(mean), float(variance)

    def step(self, state: int, action: int, rng: np.random.Generator):
        assert action in self.feasible[state]
        up = rng.random(12) < self.prob_up
        y = round(float(self.grid[state] + np.dot(self.portfolios[action], np.where(up, self.up, self.down))), 2)
        reward = float(1 - np.exp(-self.alpha*y))
        if y < self.low:
            return self.low_state, reward
        if y >= self.high:
            return self.high_state, reward
        return int(np.floor(y + 1e-10)) - self.low, reward

    def evaluate(self, policy: np.ndarray):
        """Exact value of a row-stochastic state-by-action policy."""
        r = np.sum(policy * self.reward, axis=1)
        p = np.einsum("sa,sat->st", policy, self.transition)
        return np.linalg.solve(np.eye(self.n) - self.gamma*p, r)

    def deterministic(self, actions: np.ndarray):
        policy = np.zeros((self.n, 4))
        policy[np.arange(self.n), actions] = 1
        return policy

    def epsilon_greedy(self, actions: np.ndarray, epsilon: float):
        policy = np.zeros((self.n, 4))
        for s in range(self.n):
            policy[s, self.feasible[s]] = epsilon / len(self.feasible[s])
            policy[s, actions[s]] += 1-epsilon
        return policy


def greedy(market: Market, values: np.ndarray, previous=None):
    q = market.reward + market.gamma * np.einsum("sat,t->sa", market.transition, values)
    actions = np.empty(market.n, dtype=int)
    for s in range(market.n):
        best = max(q[s, market.feasible[s]])
        if previous is not None and previous[s] in market.feasible[s] and q[s, previous[s]] >= best - 1e-12:
            actions[s] = previous[s]
        else:
            actions[s] = market.feasible[s][np.argmax(q[s, market.feasible[s]])]
    return actions, q




def pilot():
    """Reproduce the parameter checks and random-action episode pilot."""
    market = Market()
    rng = np.random.default_rng(683200)
    lengths = []
    low_exits = 0
    for _ in range(2000):
        state = market.x0-market.low
        weeks = 0
        while state < market.n:
            action = int(rng.choice(market.feasible[state]))
            state, _ = market.step(state, action, rng)
            weeks += 1
        lengths.append(weeks)
        low_exits += int(state == market.low_state)
    print("A mean/variance:", market.mean_variance(0))
    print("D mean/variance:", market.mean_variance(3))
    print("Pilot mean/median/p95/max weeks:", np.mean(lengths), np.median(lengths), np.quantile(lengths,.95), max(lengths))
    print("Pilot low/high exit fractions:", low_exits/2000, 1-low_exits/2000)


"""Task 1: synchronous value iteration from zero."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def solve(market: Market, eta=1e-10):
    v = np.zeros(market.n)
    history = [v[market.x0-market.low]]
    for sweep in range(1, 10000):
        actions, q = greedy(market, v)
        new = q[np.arange(market.n), actions]
        history.append(new[market.x0-market.low])
        if np.max(np.abs(new-v)) <= eta:
            return new, np.array(history), sweep
        v = new
    raise RuntimeError("Value iteration did not converge")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eta", type=float, default=1e-10)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    market = Market()
    pilot()
    v, history, sweeps = solve(market, args.eta)
    actions, _ = greedy(market, v)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5.0, 2.2))
    plt.plot(np.arange(len(history)), history, lw=1.7)
    plt.xlabel("Sweep k"); plt.ylabel(r"$v_k(100)$"); plt.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(out/"value_iteration.pdf"); plt.close()
    print(f"sweeps={sweeps} value_x0={v[10]:.10f} greedy_x0={market.names[actions[10]]}")


if __name__ == "__main__":
    main()
