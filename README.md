# CS221 Final Project: Kaggriculture Agent

Agents for the two-player Kaggle farming and market game
[Kaggriculture](https://www.kaggle.com/competitions/kaggriculture), built on
`kaggle-environments` 1.33.3.

The main approach is a depth-limited expectimax over crop choice. Max nodes are the 5 crops.
Chance nodes model how much of its visible crop supply the opponent sells: 0%, 50% or 100%.
Leaf nodes use a heuristic net-profit-per-day value computed with the game's `market_price`
function. Walking, watering, harvesting and selling are rule-based.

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
| `agents/agent_expectimax.py` | `expectimax_agent`: main approach; `expectimax_no_opp`: ablation with the opponent model removed (opponent assumed to sell 0) |
| `agent_evaluate.py` | Evaluation script: seeds 0..N-1, alternating seats, one row per game written to CSV |
| `results_expectimax.csv` | Results used in the progress report: 6 agents x 2 opponents (`random`, `greedy`) x 100 seeds |

## Running the evaluation

Set the opponent and output file in the `__main__` block of `agent_evaluate.py`, then run:

```bash
.venv/bin/python agent_evaluate.py
```

Every agent registered in `AGENTS` plays `num_games` games against the chosen opponent. Results
are appended to the output CSV. Re-running with the same output file adds duplicate rows.

Games involving only deterministic agents (for example, any agent vs. `greedy`) are fully
reproducible. Games against Kaggle's built-in `random` agent vary slightly between runs,
because that agent is unseeded.

## AI use

Generated with Claude Code (not part of the core contribution): `README.md`, `requirements.txt`,
`.gitignore` (boilerplate). AI-assisted debugging and other AI use are described in the report's
AI-Use Disclosure Statement.
