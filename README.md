# CS221 Final Project: Kaggriculture Agent

Agents for the two-player Kaggle farming and market game
[Kaggriculture](https://www.kaggle.com/competitions/kaggriculture), built on
`kaggle-environments` 1.33.3.

The main approach is a depth-limited expectimax over crop choice. Max nodes are the 5 crops.
Chance nodes model how much of its visible crop supply the opponent sells: 0%, 50% or 100%.
Leaf nodes use a heuristic net-profit-per-day value computed with the game's `market_price`
function. Walking, watering and harvesting are rule-based.

Melon selling has three interchangeable policies:

- `threshold`: sell only when the price is at least $200. This is the original rule.
- `liquidate`: the threshold rule, plus spreading any unsold melons evenly over days 25–29.
- `mdp`: a finite-horizon selling MDP solved by backward induction once per day. The state is
  (day, shed melons, market inventory) and the action is how many melons to sell today. The
  transitions include your own future harvests and the opponent's visible melon supply, using
  the same chance outcomes as the expectimax.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Layout

| File | Contents |
|---|---|
| `agents/melon_maxxer.py` | Official starter agent from the Kaggle notebook, unchanged (baseline) |
| `agents/agent_greedy.py` | `greedy`: bug-fixed `melon_maxxer` (baseline); `greedy_early`: harvests melons as soon as they reach max yield |
| `agents/agent_expectimax.py` | `expectimax_agent`: main approach with the `threshold` sell policy; `expectimax_no_opp`: ablation with the opponent model removed (opponent assumed to sell 0); `expectimax_liquidate` / `expectimax_mdp`: same crop choice with the `liquidate` / `mdp` sell policy |
| `agents/sell_mdp.py` | Selling-MDP solver used by `expectimax_mdp`. Run `python -m agents.sell_mdp` for two sanity checks |
| `agent_evaluate.py` | Evaluation script: seeds 0..N-1, alternating seats, one row per game written to CSV |
| `results_expectimax.csv` | Progress-report results: 6 agents (`random`, `melon_maxxer`, `greedy`, `greedy_early`, `expectimax`, `expectimax_no_opp`) x 2 opponents (`random`, `greedy`) x 100 seeds |
| `results_sell.csv` | Sell-policy results: `expectimax_liquidate` and `expectimax_mdp` x 2 opponents (`random`, `greedy`) x 100 seeds. Also contains `greedy` vs. `greedy` and `random` vs. `random` rows left over from the runs; filter by `agent` |

## Running the evaluation

Every agent registered in `AGENTS` plays `num_games` games against the chosen opponent.
Results are appended to the output CSV, so re-running with the same output file adds
duplicate rows. To reproduce one results file, keep only that experiment's agents in `AGENTS`
(the opponent, e.g. `greedy`, must stay registered). Then set the `evaluate(...)` call in
`__main__` and run:

```bash
.venv/bin/python agent_evaluate.py
```

| Output file | Agents to keep in `AGENTS` | Calls |
|---|---|---|
| `results_expectimax.csv` | the 6 base agents | `evaluate(num_games=100, opponent="random", ...)` and `evaluate(num_games=100, opponent="greedy", ...)` |
| `results_sell.csv` | `greedy`, `expectimax_liquidate`, `expectimax_mdp` | `evaluate(num_games=100, opponent="random", ...)` and `evaluate(num_games=100, opponent="greedy", ...)` |

Games involving only deterministic agents (for example, any agent vs. `greedy`) are fully
reproducible. Games against Kaggle's built-in `random` agent vary slightly between runs,
because that agent is unseeded.

## AI use

Generated with Claude Code (not part of the core contribution): `README.md`, `requirements.txt`,
`.gitignore` (boilerplate). AI-assisted debugging and other AI use are described in the report's
AI-Use Disclosure Statement.
