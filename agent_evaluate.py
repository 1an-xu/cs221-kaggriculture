import csv
import os
import statistics
from kaggle_environments import make
from agents.melon_maxxer import melon_maxxer
from agents.agent_greedy import greedy, greedy_early
from agents.agent_expectimax import expectimax_agent, expectimax_no_opp, expectimax_liquidate, expectimax_mdp

# Register agents to evaluate here
AGENTS = {
    "random": "random",
    "melon_maxxer": melon_maxxer,
    "greedy": greedy,
    "greedy_early": greedy_early,
    "expectimax": expectimax_agent,
    "expectimax_no_opp": expectimax_no_opp,
    "expectimax_liquidate": expectimax_liquidate,
    "expectimax_mdp": expectimax_mdp,
}


def evaluate(num_games=10, opponent="random", output_csv="results.csv"):
    all_rows = []
    file_exists = os.path.isfile(output_csv)
    # Look up the opponent in AGENTS so custom agents can be opponents;
    # fall back to the raw string for kaggle built-ins not registered above.
    opponent_fn = AGENTS.get(opponent, opponent)

    for agent_name, agent_fn in AGENTS.items():
        scores = []
        wins = 0

        for i in range(num_games):
            seed = i
            # Alternate seats between Player 0 and Player 1 to eliminate first-mover market advantage
            seat = i % 2
            players = [agent_fn, opponent_fn] if seat == 0 else [opponent_fn, agent_fn]

            env = make("kaggriculture", configuration={"seed": seed})
            env.run(players)

            final_step = env.steps[-1]
            my_score = final_step[seat].reward
            opp_score = final_step[1 - seat].reward

            scores.append(my_score)
            if my_score > opp_score:
                wins += 1

            all_rows.append({
                "agent": agent_name,
                "opponent": opponent,
                "seed": seed,
                "seat": seat,
                "score": my_score,
                "opp_score": opp_score,
                "win": int(my_score > opp_score),
                "tie": int(my_score == opp_score),
            })

        mean_score = statistics.mean(scores)
        std_score = statistics.stdev(scores) if len(scores) > 1 else 0.0
        win_rate = (wins / num_games) * 100

        print(
            f"[{agent_name:<14}] Games: {num_games} | "
            f"Mean: {mean_score:>8.2f} | "
            f"Std: {std_score:>7.2f} | "
            f"Min: {min(scores):>8.2f} | "
            f"Max: {max(scores):>8.2f} | "
            f"Win Rate: {win_rate:>5.1f}%"
        )

    # Write per-game results to CSV for downstream plotting and comparison
    # Append so runs against different opponents accumulate in one file;
    # only write the header when creating the file.
    fieldnames = ["agent", "opponent", "seed", "seat", "score", "opp_score", "win", "tie"]
    with open(output_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSaved {len(all_rows)} rows to {output_csv}")


if __name__ == "__main__":
    # Filter AGENTS before running (evaluate() appends to output_csv):
    # - results_expectimax.csv: 6 base agents vs. "random" and "greedy" (100 games each)
    # - results_sell.csv: "expectimax_liquidate" & "expectimax_mdp" vs. "greedy" & “random”(100 games)
    evaluate(num_games=100, opponent="random", output_csv="results_sell.csv")