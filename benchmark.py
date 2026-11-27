"""Benchmark a given agent against the top competitive agents.

Runs seat-swapped pairs ensuring both agents start an equal number of times.
For 4 runs:
  - Game 1 (Seed S):   Agent X (P1, starts) vs Opponent (P2)
  - Game 2 (Seed S):   Opponent (P1, starts) vs Agent X (P2)
  - Game 3 (Seed S+1): Agent X (P1, starts) vs Opponent (P2)
  - Game 4 (Seed S+1): Opponent (P1, starts) vs Agent X (P2)

Usage:
  python benchmark.py --agent_x student_agent_julia3
  python benchmark.py --agent_x student_agent_julia3 --runs 4 --seed 1234
  python benchmark.py --agent_x student_agent_julia3 --opponents student_agent_julia2 student_agent_julia greedy_agent
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import List, Dict, Any

import constants
from helpers import new_game
from simulator import Simulator, get_args

# Ranked pool of competitive benchmark agents in descending order of strength:
DEFAULT_RANKED_AGENTS = [
    "student_agent_julia12",
    "student_agent_julia11",
    "student_agent_julia10",
    "student_agent_julia9",
    "student_agent_julia5",
    "student_agent_bora3",
    "student_agent_julia8",
    "student_agent_julia6",
    "student_agent_julia7",
    "student_agent_julia2",
    "student_agent_julia3",
    "student_agent_julia4",
    "student_agent_bora2",
    "student_agent_julia",
    "greedy_agent",
    "student_agent_mcts",
    "random_agent",
]


def pick_top_opponents(agent_x: str, count: int = 3, override_opponents: List[str] | None = None) -> List[str]:
    """Select the top `count` opponents excluding agent_x."""
    if override_opponents:
        return [opp for opp in override_opponents if opp != agent_x][:count]
    
    candidates = [agent for agent in DEFAULT_RANKED_AGENTS if agent != agent_x]
    return candidates[:count]


def run_benchmark(agent_x: str, opponents: List[str], runs_per_opp: int = 4, base_seed: int = 42, strict: bool = False):
    if runs_per_opp % 2 != 0:
        raise ValueError(f"runs_per_opp must be an even integer to guarantee equal starts; got {runs_per_opp}")

    pairs_per_opp = runs_per_opp // 2
    print("=" * 80)
    print(f"BENCHMARK SUITE: Evaluating '{agent_x}' against {len(opponents)} top opponents")
    print(f"Configuration: {runs_per_opp} games per opponent ({pairs_per_opp} seat-swapped pairs, each starting {pairs_per_opp} times)")
    print(f"Opponents: {', '.join(opponents)}")
    print(f"Base seed: {base_seed} | Strict mode: {strict}")
    print("=" * 80)

    import agents  # registers built-in agents
    constants.configure_rules(allow_moves=constants.ALLOW_MOVES, win_length=constants.WIN_LENGTH)

    overall_results: Dict[str, Dict[str, Any]] = {}
    total_x_wins = 0
    total_x_draws = 0
    total_x_losses = 0
    total_games = 0
    all_x_times = []

    seed_offset = base_seed

    for idx, opp in enumerate(opponents, 1):
        print(f"\n[{idx}/{len(opponents)}] Testing '{agent_x}' vs '{opp}' ({runs_per_opp} games)...", flush=True)
        
        sim_argv = [
            "--player_1", agent_x,
            "--player_2", opp,
            "--autoplay",
            "--autoplay_runs", str(runs_per_opp),
            "--seed", str(seed_offset),
        ]
        if strict:
            sim_argv.append("--strict")

        args = get_args(sim_argv)
        sim = Simulator(args)

        start_time = time.time()
        tally = sim.autoplay()
        elapsed = time.time() - start_time

        x_label = agent_x if agent_x != opp else f"{agent_x} (player_1)"
        opp_label = opp if agent_x != opp else f"{opp} (player_2)"

        t_x = tally[x_label]
        t_opp = tally[opp_label]

        wins = t_x["W"]
        draws = t_x["D"]
        losses = t_x["L"]
        p1_wins = t_x["as_p1_wins"]
        p2_wins = wins - p1_wins
        times = t_x["times"] or [0.0]
        strikes = t_x["strikes"]
        pct = 100.0 * (wins + 0.5 * draws) / runs_per_opp

        total_x_wins += wins
        total_x_draws += draws
        total_x_losses += losses
        total_games += runs_per_opp
        all_x_times.extend(times)

        overall_results[opp] = {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "pct": pct,
            "p1_wins": p1_wins,
            "p2_wins": p2_wins,
            "mean_time": sum(times) / len(times),
            "max_time": max(times),
            "strikes": strikes,
            "forfeits": t_x["forfeits"],
            "elapsed": elapsed,
        }

        seed_offset += pairs_per_opp

    # Overall Summary Table
    print("\n" + "=" * 80)
    print(f"BENCHMARK RESULTS SUMMARY FOR: {agent_x}")
    print("=" * 80)
    print(f"{'Opponent':<26} | {'W':>3} {'D':>3} {'L':>3} | {'Score %':>7} | {'As P1 (Starts)':>15} | {'As P2 (2nd)':>13} | {'Mean Time':>9} | {'Max Time':>8}")
    print("-" * 96)

    for opp, res in overall_results.items():
        p1_str = f"{res['p1_wins']}/{pairs_per_opp} wins"
        p2_str = f"{res['p2_wins']}/{pairs_per_opp} wins"
        print(f"{opp:<26} | {res['wins']:3d} {res['draws']:3d} {res['losses']:3d} | {res['pct']:6.1f}% | {p1_str:>15} | {p2_str:>13} | {res['mean_time']:8.3f}s | {res['max_time']:7.2f}s")

    print("-" * 96)
    total_pct = 100.0 * (total_x_wins + 0.5 * total_x_draws) / total_games if total_games else 0.0
    overall_mean_time = sum(all_x_times) / len(all_x_times) if all_x_times else 0.0
    overall_max_time = max(all_x_times) if all_x_times else 0.0
    print(f"{'TOTAL / OVERALL':<26} | {total_x_wins:3d} {total_x_draws:3d} {total_x_losses:3d} | {total_pct:6.1f}% |               |               | {overall_mean_time:8.3f}s | {overall_max_time:7.2f}s")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Benchmark an agent against the top opponents")
    parser.add_argument("--agent_x", type=str, default="student_agent_julia3", help="Target agent to evaluate")
    parser.add_argument("--opponents", nargs="*", default=None, help="List of opponents (defaults to top 3)")
    parser.add_argument("--runs", type=int, default=4, help="Games per opponent (even number, default 4)")
    parser.add_argument("--seed", type=int, default=42, help="Base seed")
    parser.add_argument("--strict", action="store_true", default=False, help="Run in strict subprocess mode")
    args = parser.parse_args()

    opponents = pick_top_opponents(args.agent_x, count=3, override_opponents=args.opponents)
    run_benchmark(args.agent_x, opponents, runs_per_opp=args.runs, base_seed=args.seed, strict=args.strict)


if __name__ == "__main__":
    main()
