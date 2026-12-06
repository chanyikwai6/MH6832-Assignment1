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



def policy_iteration(market: Market):
    actions = np.array([a[0] for a in market.feasible])
    policies, history = [], []
    for _ in range(100):
        policies.append(actions.copy())
        v = market.evaluate(market.deterministic(actions))
        history.append(v[market.x0-market.low])
        improved, _ = greedy(market, v, actions)
        if np.array_equal(improved, actions):
            return v, actions, policies, np.array(history)
        actions = improved
    raise RuntimeError("Policy iteration did not converge")



"""Task 3: first-visit MC exploring starts and on-policy epsilon-greedy."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def train(market, kind, epsilon, seed, episodes, checkpoints, benchmark):
    rng = np.random.default_rng(seed)
    actions = np.array([a[0] for a in market.feasible])  # lowest-index tie rule
    sums = np.zeros((market.n, 4)); counts = np.zeros((market.n, 4), dtype=int)
    records = []
    for episode in range(1, episodes+1):
        if kind == "ES":
            s, forced = market.pairs[rng.integers(len(market.pairs))]
        else:
            s, forced = market.x0-market.low, None
        trajectory = []
        while s < market.n:
            if forced is not None:
                a = forced; forced = None
            elif kind == "ES":
                a = actions[s]
            else:
                a = actions[s] if rng.random() >= epsilon else int(rng.choice(market.feasible[s]))
            next_s, reward = market.step(s, a, rng)
            trajectory.append((s, a, reward))
            s = next_s
            if len(trajectory) > 100000:
                raise RuntimeError("Episode too long")
        ret = 0.0
        first_returns = {}
        for s, a, reward in reversed(trajectory):
            ret = reward + market.gamma*ret
            first_returns[(s,a)] = ret  # reverse overwrite leaves first visit
        visited = set()
        for (s,a), ret in first_returns.items():
            sums[s,a] += ret; counts[s,a] += 1; visited.add(s)
        for s in visited:
            q = sums[s, market.feasible[s]] / np.maximum(counts[s, market.feasible[s]], 1)
            actions[s] = market.feasible[s][np.argmax(q)]
        if episode in checkpoints:
            policy = market.deterministic(actions) if kind == "ES" else market.epsilon_greedy(actions, epsilon)
            value = market.evaluate(policy)[market.x0-market.low]
            records.append({"episodes":episode,"gap":float(benchmark-value),"value":float(value),"greedy_x0":str(market.names[actions[10]])})
    return actions, records, counts


def test_policy(market, actions, epsilon, seed, episodes):
    rng = np.random.default_rng(seed)
    exits = np.zeros(2, dtype=int); lengths = []
    for _ in range(episodes):
        s = market.x0-market.low; weeks = 0
        while s < market.n:
            a = actions[s] if rng.random() >= epsilon else int(rng.choice(market.feasible[s]))
            s, _ = market.step(s, a, rng)
            weeks += 1
            if weeks > 100000:
                raise RuntimeError("Test episode too long")
        exits[0 if s == market.low_state else 1] += 1
        lengths.append(weeks)
    return {"low_fraction":exits[0]/episodes,"high_fraction":exits[1]/episodes,"mean_weeks":float(np.mean(lengths))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--test-episodes", type=int, default=10000)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    market = Market(); benchmark, _, _, _ = policy_iteration(market)
    checkpoints = [n for n in [100, 1000, 5000, args.episodes] if n <= args.episodes]
    if len(set(checkpoints)) < 3:
        raise ValueError("Need at least three checkpoints; set --episodes >= 1000")
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    configs = [("ES",0.0,683201),("eps05",0.05,683202),("eps20",0.20,683203)]
    result = {"benchmark_x0":float(benchmark[10]),"checkpoints":checkpoints,"training_episodes_each":args.episodes,"runs":{}}
    plt.figure(figsize=(5.2, 2.5))
    for name, eps, seed in configs:
        actions, records, counts = train(market, "ES" if name == "ES" else "epsilon", eps, seed, args.episodes, checkpoints, benchmark[10])
        result["runs"][name] = {"epsilon":eps,"seed":seed,"records":records,"final_actions":market.names[actions].tolist(),"visited_pairs":int(np.sum(counts>0))}
        plt.plot([r["episodes"] for r in records], [r["gap"] for r in records], "o-", label=name)
        print(name, records)
        if name in ("ES","eps05"):
            result["runs"][name]["test"] = test_policy(market, actions, eps, 683210 if name == "ES" else 683211, args.test_episodes)
    plt.xscale("log"); plt.xlabel("Training episodes n"); plt.ylabel(r"$v^*(100)-v_{\pi_n}(100)$")
    plt.grid(alpha=.25); plt.legend(frameon=False, ncol=3, fontsize=8)
    plt.tight_layout(); plt.savefig(out/"exploration_sensitivity.pdf"); plt.close()
    result["test_episodes_each"] = args.test_episodes
    (out/"results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k:result["runs"][k]["test"] for k in ("ES","eps05")}, indent=2))


if __name__ == "__main__":
    main()
