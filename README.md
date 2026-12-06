# MH6832 Assignment 1: Binomial portfolio control

The three independent task files use the same market, grid and four portfolios. No market data downloads are needed.

## Setup

Use Python 3.10 or later. Create a virtual environment and install NumPy and Matplotlib from the repository directory.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "numpy>=2.0,<3" "matplotlib>=3.8,<4"
```

**macOS/Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy>=2.0,<3" "matplotlib>=3.8,<4"
```

## Reproduce the report

Run these from the repository directory:

```powershell
python task1.py --eta 1e-10 --output results
python task2.py --output results
python task3.py --episodes 20000 --test-episodes 10000 --output results
```

Each command can also be run individually:

- **Task 1:** Prints the market and pilot checks, the final value and portfolio; saves Figure 1 to `results/value_iteration.pdf`.
- **Task 2:** Prints Table 1 and the value-iteration comparison; saves Figure 2 to `results/policy_iteration.pdf`.
- **Task 3:** Prints checkpoint and exit-test results; saves Figure 3 to `results/exploration_sensitivity.pdf` and the numerical results, including Table 2, to `results/results.json`.

### Expected results

At initial wealth 100, Task 1 reports a value of approximately `16.7994160063` and portfolio `A`. Task 2 reports approximately `16.7994160079`; its final portfolio at wealth 100 is also `A`. Task 2 checks that the largest value difference over all grid states is below `1e-8`. Minor floating-point differences can occur across environments.

## Market

Twelve stocks have independent returns across stocks and weeks. For stocks 1–12 the up probabilities are `0.41, 0.42, ..., 0.52`, and the return pairs `(up, down)` repeat every four stocks: `(+0.10,-0.06)`, `(+0.12,-0.08)`, `(+0.14,-0.10)`, `(+0.16,-0.07)`. Each portfolio gives dollar allocations in stock order:

| Portfolio | Allocations | Total |
|---|---|---:|
| A | 4, 3, 3, 2, 4, 3, 2, 2, 2, 2, 2, 1 | 30 |
| B | 0, 0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5 | 50 |
| C | 8, 8, 8, 8, 8, 8, 8, 8, 6, 0, 0, 0 | 70 |
| D | 0, 0, 0, 0, 10, 10, 10, 10, 10, 15, 15, 20 | 100 |

The feasible actions invest at most current wealth. Cash earns zero interest. The integer wealth grid is 90–109, initial wealth 100, and wealth below 90 or at least 110 ends an episode. The reward uses unprojected wealth; the next budget is floored to the grid. All gains are exact multiples of one cent, so the implementation rounds floating-point noise to cents before applying exit and projection rules. Utility is `1-exp(-0.02*y)` and weekly discount is `0.95`. Twelve simultaneous up moves under D reach the upper boundary. All `2^12` outcomes are enumerated for dynamic programming and exact evaluation.

The 2,000-episode pilot starts at 100, chooses uniformly among feasible actions and uses seed 683200. Its mean, median, 95th percentile and maximum lengths are 14.837, 11, 38.05 and 87 weeks; the lower/upper exit fractions are 0.0395/0.9605. Portfolio A has mean gain 0.468 and variance 0.80335488; D has mean 2.584 and variance 15.792384, illustrating the risk–return trade-off.

## Algorithms and seeds

Value iteration starts from zero with tolerance `1e-10`. Policy iteration starts with A in every state, evaluates policies by solving a finite linear system, and retains the current action when values differ by at most `1e-12`. Both enumerate the market law.

Each Monte Carlo run starts with zero action values and A at each state; ties select the lowest-index feasible action. Exploring starts draws uniformly over all feasible state-action pairs (seed 683201), forces that first action, and then follows the deterministic policy. The on-policy runs begin at 100 and use epsilon 0.05 and 0.20 (seeds 683202 and 683203). Each episode runs to exit; first-visit returns are sample averaged and visited states improved after every episode. Frozen policies are evaluated at 100 after 100, 1,000, 5,000 and 20,000 episodes using the known law; the epsilon-greedy policies retain exploration. Final ES and epsilon 0.05 policies are tested for 10,000 fresh episodes each, with seeds 683210 and 683211.
