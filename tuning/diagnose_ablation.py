"""Focused 4-way ablation isolating even_depth_commit vs normal ID and Opening Book impact."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import gc
import os
import sys
import time
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import constants
import agents
from helpers import new_game, execute_move, check_endgame
from store import AGENT_REGISTRY
from tuning.features import TunableJuliaAgent, baseline_weights
from tuning.pipeline import build_48_config_seeds


def _worker_ablation(args):
    pairs_list, weights_a, time_a, even_a, opp_spec = args
    constants.configure_rules(allow_moves=True, win_length=4)
    w = d = l = p1w = p2w = 0
    ta = []
    for seed, _, _ in pairs_list:
        for swap in (False, True):
            board, reserves, _, _ = new_game(seed)
            ag_a = TunableJuliaAgent(
                weights=weights_a,
                opening_book=None,
                time_budget=time_a,
                fixed_depth=None,
                even_depth_commit=even_a,
            )
            ag_b = AGENT_REGISTRY[opp_spec]()
            p1, p2 = (ag_b, ag_a) if swap else (ag_a, ag_b)
            ply = 0
            winner = 0
            while True:
                over, winner, _ = check_endgame(board, reserves, (ply % 2) + 1, ply)
                if over:
                    break
                player = (ply % 2) + 1
                opp = 3 - player
                t0 = time.perf_counter()
                mv = (p1 if player == 1 else p2).step(board, reserves, player, opp)
                dt = time.perf_counter() - t0
                if (player == 1 and not swap) or (player == 2 and swap):
                    ta.append(dt)
                if mv is not None:
                    execute_move(board, reserves, player, mv)
                ply += 1
            a_seat = 2 if swap else 1
            if winner == 0:
                d += 1
            elif winner == a_seat:
                w += 1
                if a_seat == 1: p1w += 1
                else: p2w += 1
            else:
                l += 1
            del ag_a, ag_b, p1, p2
            gc.collect()
    return w, d, l, p1w, p2w, ta


def run_test(label, weights_a, time_a, even_a, opp_spec, pairs_cfgs, workers=4):
    chunk = max(1, (len(pairs_cfgs) + workers - 1) // workers)
    tasks = [
        (pairs_cfgs[i:i + chunk], weights_a, time_a, even_a, opp_spec)
        for i in range(0, len(pairs_cfgs), chunk)
    ]
    wt = dt = lt = p1t = p2t = 0
    tall = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for w, d, l, p1w, p2w, ta in ex.map(_worker_ablation, tasks):
            wt += w; dt += d; lt += l; p1t += p1w; p2t += p2w
            tall.extend(ta)
    pct = 100.0 * (wt + 0.5 * dt) / max(1, wt + dt + lt)
    print(f"{label:32s} vs {opp_spec:22s}: {wt:2d}W-{dt:2d}D-{lt:2d}L ({pct:5.1f}%) | P1={p1t}/{len(pairs_cfgs)} P2={p2t}/{len(pairs_cfgs)} | mean={np.mean(tall):.2f}s max={max(tall):.2f}s", flush=True)


if __name__ == "__main__":
    cfgs = build_48_config_seeds()
    # 12 pairs = 24 games covering Corner(4), Edge(4), Center(4) evenly!
    pair_cfgs = [cfgs[(i * 4) % 48] for i in range(12)]
    w0 = baseline_weights()
    t0 = time.time()
    print("=== ABLATION DIAGNOSTIC (24 games per matchup, 48-config balanced) ===", flush=True)
    run_test("w0_178_normal (no book)", w0, 1.78, False, "student_agent_julia9", pair_cfgs, workers=4)
    run_test("w0_178_normal (no book)", w0, 1.78, False, "student_agent_bora3", pair_cfgs, workers=4)
    run_test("w0_178_normal (no book)", w0, 1.78, False, "student_agent_julia10", pair_cfgs, workers=4)
    run_test("w0_178_even   (no book)", w0, 1.78, True,  "student_agent_julia9", pair_cfgs, workers=4)
    print(f"Done in {(time.time()-t0)/60:.1f} min.", flush=True)
