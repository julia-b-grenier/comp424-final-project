"""Exhaustive 6-Agent Championship Round Robin (all 48 starting configs x 2 seats = 96 games/pairing).

Agents:
  - student_agent_julia13
  - student_agent_julia12
  - student_agent_julia11
  - student_agent_julia10
  - student_agent_julia9
  - student_agent_bora3

Features:
  - Tests all 48 (obstacle_cell, removed_size) starting setups as both P1 and P2 (1,440 games total)
  - Incremental JSON checkpointing every 6 pairs (12 games) with --resume support
  - Tracks W/D/L, P1 vs P2 splits, mean/max step times, soft-timeouts (>2.0s), and obstacle orbits
  - Computes Bradley-Terry Maximum-Likelihood Elo ratings anchored at bora3 = 1500
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import math
import os
import sys
import time
from itertools import combinations

import numpy as np
from scipy.optimize import minimize

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import constants
import agents
from helpers import new_game, execute_move, check_endgame, check_move_validity, random_move
from store import AGENT_REGISTRY
from tuning.pipeline import build_48_config_seeds, ARTIFACTS_DIR
from tuning.symmetry import OBS_ORBIT, ORBIT_NAMES

CHAMPIONS = [
    "student_agent_julia13",
    "student_agent_julia12",
    "student_agent_julia11",
    "student_agent_julia10",
    "student_agent_julia9",
    "student_agent_bora3",
]


def _worker_pair_batch(args):
    """Play a batch of (seed, obs_idx, rem_size) pairs with seats swapped."""
    pairs_batch, agent_a, agent_b = args
    constants.configure_rules(allow_moves=True, win_length=4)
    records = []

    for seed, obs_idx, rem_size in pairs_batch:
        orbit = OBS_ORBIT[obs_idx]
        for swap in (False, True):
            b, r, _, _ = new_game(seed)
            ag_a = AGENT_REGISTRY[agent_a]()
            ag_b = AGENT_REGISTRY[agent_b]()
            p1, p2 = (ag_b, ag_a) if swap else (ag_a, ag_b)
            ply = 0
            winner = 0
            ta = []
            tb = []
            soft_a = soft_b = 0
            ill_a = ill_b = 0

            while True:
                over, winner, _ = check_endgame(b, r, (ply % 2) + 1, ply)
                if over:
                    break
                pl = (ply % 2) + 1
                opp = 3 - pl
                cur_ag = p1 if pl == 1 else p2
                is_a = (pl == 1 and not swap) or (pl == 2 and swap)

                t0 = time.perf_counter()
                try:
                    mv = cur_ag.step(b, r, pl, opp)
                except Exception:
                    mv = None
                dt = time.perf_counter() - t0

                if is_a:
                    ta.append(dt)
                    if dt > constants.STEP_TIME_LIMIT:
                        soft_a += 1
                else:
                    tb.append(dt)
                    if dt > constants.STEP_TIME_LIMIT:
                        soft_b += 1

                if not check_move_validity(b, r, pl, mv) or dt > constants.STEP_TIME_LIMIT:
                    if not check_move_validity(b, r, pl, mv):
                        if is_a:
                            ill_a += 1
                        else:
                            ill_b += 1
                    mv = random_move(b, r, pl)

                if mv is not None:
                    execute_move(b, r, pl, mv)
                ply += 1

            seat_a = 2 if swap else 1
            res_a = 0.5 if winner == 0 else (1.0 if winner == seat_a else 0.0)
            records.append({
                "seed": seed,
                "obs_idx": obs_idx,
                "orbit": orbit,
                "rem": rem_size,
                "seat_a": seat_a,
                "res_a": res_a,
                "plies": ply,
                "mean_a": float(np.mean(ta)) if ta else 0.0,
                "max_a": max(ta) if ta else 0.0,
                "mean_b": float(np.mean(tb)) if tb else 0.0,
                "max_b": max(tb) if tb else 0.0,
                "n_a": len(ta),
                "n_b": len(tb),
                "soft_a": soft_a,
                "soft_b": soft_b,
                "ill_a": ill_a,
                "ill_b": ill_b,
            })
            del ag_a, ag_b, p1, p2
            gc.collect()

    return records


def compute_bradley_terry_elo(agents_list: list[str], pairing_stats: dict) -> dict[str, float]:
    """Compute Maximum-Likelihood Bradley-Terry Elo ratings anchored at bora3 = 1500.0."""
    idx = {a: i for i, a in enumerate(agents_list)}
    n = len(agents_list)
    # Build expected point matrix S_ij = wins_i_vs_j + 0.5 * draws_i_vs_j, N_ij = games_ij
    S = np.zeros((n, n), dtype=np.float64)
    N = np.zeros((n, n), dtype=np.float64)
    for key, st in pairing_stats.items():
        a, b = st["agent_a"], st["agent_b"]
        i, j = idx[a], idx[b]
        g = st["W"] + st["D"] + st["L"]
        if g == 0:
            continue
        sa = st["W"] + 0.5 * st["D"]
        sb = st["L"] + 0.5 * st["D"]
        S[i, j] += sa
        S[j, i] += sb
        N[i, j] += g
        N[j, i] += g

    # Fit log-strengths r (Elo = 1500 + 400 / ln(10) * r)
    def neg_log_lik(r):
        # Small prior prevents divergence if undefeated
        loss = 0.005 * float(np.sum(r * r))
        for i in range(n):
            for j in range(i + 1, n):
                if N[i, j] <= 0:
                    continue
                diff = max(-15.0, min(15.0, r[i] - r[j]))
                p = 1.0 / (1.0 + math.exp(-diff))
                loss -= S[i, j] * math.log(p + 1e-12) + S[j, i] * math.log(1.0 - p + 1e-12)
        return loss

    res = minimize(neg_log_lik, np.zeros(n), method="BFGS")
    r = res.x
    anchor_idx = idx.get("student_agent_bora3", n - 1)
    elo_scale = 400.0 / math.log(10.0)
    elos = {a: 1500.0 + elo_scale * (float(r[idx[a]]) - float(r[anchor_idx])) for a in agents_list}
    return elos


def summarize_pairing(agent_a: str, agent_b: str, games: list[dict]) -> dict:
    w = sum(1 for g in games if g["res_a"] == 1.0)
    d = sum(1 for g in games if g["res_a"] == 0.5)
    l = sum(1 for g in games if g["res_a"] == 0.0)
    p1_w = sum(1 for g in games if g["seat_a"] == 1 and g["res_a"] == 1.0)
    p1_l = sum(1 for g in games if g["seat_a"] == 1 and g["res_a"] == 0.0)
    p2_w = sum(1 for g in games if g["seat_a"] == 2 and g["res_a"] == 1.0)
    p2_l = sum(1 for g in games if g["seat_a"] == 2 and g["res_a"] == 0.0)

    tot_steps_a = sum(g["n_a"] for g in games)
    mean_a = sum(g["mean_a"] * g["n_a"] for g in games) / max(1, tot_steps_a)
    max_a = max((g["max_a"] for g in games), default=0.0)
    tot_steps_b = sum(g["n_b"] for g in games)
    mean_b = sum(g["mean_b"] * g["n_b"] for g in games) / max(1, tot_steps_b)
    max_b = max((g["max_b"] for g in games), default=0.0)

    orbits = {}
    for orb in range(3):
        og = [g for g in games if g["orbit"] == orb]
        ow = sum(1 for g in og if g["res_a"] == 1.0)
        od = sum(1 for g in og if g["res_a"] == 0.5)
        ol = sum(1 for g in og if g["res_a"] == 0.0)
        orbits[ORBIT_NAMES[orb]] = {"W": ow, "D": od, "L": ol, "pct": 100.0 * (ow + 0.5 * od) / max(1, len(og))}

    return {
        "agent_a": agent_a,
        "agent_b": agent_b,
        "W": w, "D": d, "L": l,
        "pct_a": 100.0 * (w + 0.5 * d) / max(1, w + d + l),
        "p1_w": p1_w, "p1_l": p1_l,
        "p2_w": p2_w, "p2_l": p2_l,
        "mean_a": mean_a, "max_a": max_a,
        "mean_b": mean_b, "max_b": max_b,
        "soft_a": sum(g["soft_a"] for g in games),
        "soft_b": sum(g["soft_b"] for g in games),
        "ill_a": sum(g["ill_a"] for g in games),
        "ill_b": sum(g["ill_b"] for g in games),
        "orbits": orbits,
    }


def write_report(ckpt_path: str, log_fn, agents_list: list[str], raw_games: dict) -> None:
    stats = {}
    for key, glist in raw_games.items():
        if glist:
            a, b = key.split("__vs__")
            stats[key] = summarize_pairing(a, b, glist)

    elos = compute_bradley_terry_elo(agents_list, stats)
    ranked = sorted(agents_list, key=lambda a: elos[a], reverse=True)

    lines = []
    lines.append("=" * 98)
    lines.append(f"{len(agents_list)}-AGENT CHAMPIONSHIP LEADERBOARD (Exhaustive 48 Configs x 2 Seats = 96 Games/Pairing)")
    lines.append("=" * 98)
    lines.append(f"{'Rank':>4s} | {'Agent':24s} | {'Elo':>6s} | {'Games':>5s} | {'W':>3s} {'D':>3s} {'L':>3s} | {'Score %':>7s} | {'MeanT':>6s} | {'MaxT':>5s} | {'SoftTO':>6s}")
    lines.append("-" * 98)

    agent_totals = {a: {"W": 0, "D": 0, "L": 0, "t_sum": 0.0, "steps": 0, "max_t": 0.0, "soft": 0} for a in agents_list}
    for key, glist in raw_games.items():
        a, b = key.split("__vs__")
        for g in glist:
            ta, tb = agent_totals[a], agent_totals[b]
            if g["res_a"] == 1.0:
                ta["W"] += 1; tb["L"] += 1
            elif g["res_a"] == 0.5:
                ta["D"] += 1; tb["D"] += 1
            else:
                ta["L"] += 1; tb["W"] += 1
            ta["t_sum"] += g["mean_a"] * g["n_a"]; ta["steps"] += g["n_a"]; ta["max_t"] = max(ta["max_t"], g["max_a"]); ta["soft"] += g["soft_a"]
            tb["t_sum"] += g["mean_b"] * g["n_b"]; tb["steps"] += g["n_b"]; tb["max_t"] = max(tb["max_t"], g["max_b"]); tb["soft"] += g["soft_b"]

    for rk, ag in enumerate(ranked, 1):
        t = agent_totals[ag]
        tot = t["W"] + t["D"] + t["L"]
        pct = 100.0 * (t["W"] + 0.5 * t["D"]) / max(1, tot)
        mt = t["t_sum"] / max(1, t["steps"])
        lines.append(f"{rk:4d} | {ag:24s} | {elos[ag]:6.1f} | {tot:5d} | {t['W']:3d} {t['D']:3d} {t['L']:3d} | {pct:6.1f}% | {mt:5.3f}s | {t['max_t']:4.2f}s | {t['soft']:6d}")

    lines.append("=" * 98)
    lines.append("PAIRWISE MATCHUP BREAKDOWN:")
    for key, st in stats.items():
        tot = st["W"] + st["D"] + st["L"]
        lines.append(
            f"  {st['agent_a']:22s} vs {st['agent_b']:22s} ({tot:2d}g): "
            f"{st['W']:2d}W-{st['D']:2d}D-{st['L']:2d}L ({st['pct_a']:5.1f}%) | "
            f"P1:+{st['p1_w']}/-{st['p1_l']} P2:+{st['p2_w']}/-{st['p2_l']} | "
            f"Orbits C:{st['orbits']['corner']['pct']:.0f}% E:{st['orbits']['edge']['pct']:.0f}% Ctr:{st['orbits']['center']['pct']:.0f}%"
        )

    out_text = "\n".join(lines)
    for ln in lines:
        log_fn(ln)

    summary_path = os.path.join(ARTIFACTS_DIR, "championship_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(out_text + "\n")

    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump({"raw_games": raw_games, "stats": stats, "elos": elos, "ranked": ranked}, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Exhaustive 4-Agent Championship Round Robin")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent worker processes (default 3)")
    parser.add_argument("--resume", action="store_true", help="Resume from saved championship_results.json")
    args = parser.parse_args()

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    ckpt_path = os.path.join(ARTIFACTS_DIR, "championship_results.json")
    log_path = os.path.join(ARTIFACTS_DIR, "championship.log")
    t_start = time.time()

    def log(msg):
        el = time.time() - t_start
        m, s = divmod(int(el), 60)
        h, m = divmod(m, 60)
        line = f"[{h:02d}h:{m:02d}m:{s:02d}s] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    raw_games: dict[str, list[dict]] = {}
    if args.resume and os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            raw_games = json.load(f).get("raw_games", {})
        log(f"Loaded checkpoint with {sum(len(v) for v in raw_games.values())} games completed.")

    configs_48 = build_48_config_seeds()
    pairings = list(combinations(CHAMPIONS, 2))
    total_games = len(pairings) * len(configs_48) * 2
    log(f"=== STARTING {len(CHAMPIONS)}-AGENT CHAMPIONSHIP ({len(pairings)} pairings x 96 games = {total_games} games, workers={args.workers}) ===")

    for p_idx, (ag_a, ag_b) in enumerate(pairings, 1):
        key = f"{ag_a}__vs__{ag_b}"
        done_list = raw_games.get(key, [])
        done_seeds = {g["seed"] for g in done_list if g["seat_a"] == 1} & {g["seed"] for g in done_list if g["seat_a"] == 2}
        remaining_cfgs = [c for c in configs_48 if c[0] not in done_seeds]

        if not remaining_cfgs:
            log(f"Pairing {p_idx}/{len(pairings)}: {ag_a} vs {ag_b} already complete (96/96 games).")
            continue

        log(f"Pairing {p_idx}/{len(pairings)}: {ag_a} vs {ag_b} ({len(remaining_cfgs)} pairs = {len(remaining_cfgs)*2} games remaining)...")
        batch_sz = 3  # 6 games per task -> frequent checkpointing + low RAM
        tasks = [(remaining_cfgs[i:i + batch_sz], ag_a, ag_b) for i in range(0, len(remaining_cfgs), batch_sz)]

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_pair_batch, t) for t in tasks]
            completed_batches = 0
            for fut in as_completed(futs):
                recs = fut.result()
                done_list.extend(recs)
                raw_games[key] = done_list
                completed_batches += 1
                if completed_batches % 2 == 0 or completed_batches == len(tasks):
                    st = summarize_pairing(ag_a, ag_b, done_list)
                    log(f"  [{ag_a} vs {ag_b}] {len(done_list)}/96g: {st['W']}W-{st['D']}D-{st['L']}L ({st['pct_a']:.1f}%) | maxT=({st['max_a']:.2f}s, {st['max_b']:.2f}s)")
                    with open(ckpt_path, "w", encoding="utf-8") as f:
                        json.dump({"raw_games": raw_games}, f)

        write_report(ckpt_path, log, CHAMPIONS, raw_games)

    log(f"=== {len(CHAMPIONS)}-AGENT CHAMPIONSHIP COMPLETE ===")


if __name__ == "__main__":
    main()
