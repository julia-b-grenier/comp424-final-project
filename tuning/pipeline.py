"""18.5-hour Resumable Multi-Core Weight Tuning, Oracle Distillation, SPSA & Opening Book Pipeline.

Stages:
  1. Diverse Self-Play Generation (all 48 obstacle/removed configs)
  2. Stratified Depth-6 Oracle Distillation across Corner / Edge / Center obstacles & phases
  3A. Cross-Validated Texel/Oracle Logistic Regression -> weights_gen1
  3B. Generation-1 Iterative Self-Play Bootstrapping + Depth-6 Oracle -> weights_gen2
  3C. Dynamic SPSA Fine-Tuning on live paired matches -> weights_spsa
  4. Canonical D4-Symmetry Depth-6/8 Opening Book Construction
  5. Full-Time Validation Tournament & standalone agents/student_agent_julia11.py export

Usage:
  python -m tuning.pipeline --dry_run
  python -m tuning.pipeline --total_hours 18.5 --workers 12 --resume
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import math
import os
import pickle
import struct
import subprocess
import sys
import time
import zlib
from collections import Counter

import numpy as np
from scipy.optimize import minimize

# Ensure repo root is importable
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import constants
import agents
from helpers import new_game, execute_move, check_endgame
from store import AGENT_REGISTRY
from tuning.symmetry import (
    OBS_ORBIT,
    ORBIT_NAMES,
    SYM_CELL_INFO,
    canonicalize_state,
    inverse_transform_move,
    transform_move,
)
from tuning.features import (
    BITS,
    NUM_FEATURES,
    TunableJuliaAgent,
    baseline_weights,
    extract_features,
)

ARTIFACTS_DIR = os.path.join(ROOT_DIR, "tuning_artifacts")


# ---------------------------------------------------------------------------
# Seed Configuration Table: find deterministic seeds for all 48 (obs_rc, rem)
# ---------------------------------------------------------------------------
def build_48_config_seeds() -> list[tuple[int, int, int]]:
    """Return list of 48 (seed, obs_idx, rem_size) covering all 16 obstacles x 3 removed sizes."""
    found = {}
    seed = 0
    while len(found) < 48 and seed < 100_000:
        _, _, obs_rc, rem = new_game(seed)
        obs_idx = obs_rc[0] * 4 + obs_rc[1]
        key = (obs_idx, rem)
        if key not in found:
            found[key] = seed
        seed += 1
    assert len(found) == 48, f"Found only {len(found)} configs"
    return [(found[(o, r)], o, r) for o in range(16) for r in range(3)]


# ---------------------------------------------------------------------------
# Logging & Progress Helpers
# ---------------------------------------------------------------------------
class PipelineLogger:
    def __init__(self, artifacts_dir: str, start_time: float, total_hours: float):
        self.dir = artifacts_dir
        os.makedirs(self.dir, exist_ok=True)
        self.log_path = os.path.join(self.dir, "pipeline.log")
        self.progress_path = os.path.join(self.dir, "PROGRESS.md")
        self.start_time = start_time
        self.deadline = start_time + total_hours * 3600.0
        self.status_lines: list[str] = []

    def elapsed_str(self) -> str:
        s = max(0.0, time.time() - self.start_time)
        h, rem = divmod(int(s), 3600)
        m, sec = divmod(rem, 60)
        return f"{h:02d}h:{m:02d}m:{sec:02d}s"

    def remaining_sec(self) -> float:
        return max(0.0, self.deadline - time.time())

    def log(self, msg: str) -> None:
        line = f"[{self.elapsed_str()}] {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def update_progress_md(self, section: str, body: str) -> None:
        self.status_lines = [s for s in self.status_lines if not s.startswith(f"## {section}\n")]
        self.status_lines.append(f"## {section}\n\n{body}\n")
        rem_h = self.remaining_sec() / 3600.0
        header = (
            f"# Goblet Gobblers 18.5h Weight & Lookup-Table Tuning Progress\n\n"
            f"- **Elapsed:** `{self.elapsed_str()}`\n"
            f"- **Remaining Budget:** `{rem_h:.2f} hours`\n\n"
        )
        with open(self.progress_path, "w", encoding="utf-8") as f:
            f.write(header + "\n".join(self.status_lines))


# ---------------------------------------------------------------------------
# Worker Functions (Top-level for Windows multiprocessing pickle safety)
# ---------------------------------------------------------------------------
def _worker_selfplay_batch(args):
    """Play a batch of diverse games and return collected positions + opening frequencies."""
    (
        batch_seeds,
        weights_list,
        opp_type,
        fast_limit,
        fixed_depth,
        rand_plies,
        rand_top_k,
        worker_seed,
    ) = args

    constants.configure_rules(allow_moves=True, win_length=4)
    constants.STEP_TIME_LIMIT = fast_limit
    rng = np.random.default_rng(worker_seed)

    positions = []      # (code, obs_bit, sp1, sp2, player_to_move, ply, outcome_p1, orbit)
    early_counts = []   # (canon_code, s0, s1, player_to_move, rem_size, obs_orbit)
    wins = draws = losses = 0

    for g_idx, (seed, obs_idx, rem_size) in enumerate(batch_seeds):
        board, reserves, _, _ = new_game(seed)
        swap = (g_idx % 2 == 1)

        ag_main = TunableJuliaAgent(
            weights=weights_list,
            time_budget=fast_limit * 0.85,
            fixed_depth=fixed_depth,
            even_depth_commit=True,
            rng_seed=int(rng.integers(1_000_000_000)),
        )
        if opp_type == "self":
            ag_opp = TunableJuliaAgent(
                weights=weights_list,
                time_budget=fast_limit * 0.85,
                fixed_depth=fixed_depth,
                even_depth_commit=True,
                rng_seed=int(rng.integers(1_000_000_000)),
            )
        elif opp_type == "julia10":
            ag_opp = AGENT_REGISTRY["student_agent_julia10"]()
        elif opp_type == "bora3":
            ag_opp = AGENT_REGISTRY["student_agent_bora3"]()
        else:
            ag_opp = AGENT_REGISTRY["student_agent_julia5"]()

        p1_ag, p2_ag = (ag_opp, ag_main) if swap else (ag_main, ag_opp)
        game_states = []
        winner = 0
        ply = 0
        obs_bit = BITS[obs_idx]
        orbit = OBS_ORBIT[obs_idx]

        while True:
            over, winner, _ = check_endgame(board, reserves, (ply % 2) + 1, ply)
            if over:
                break
            player = (ply % 2) + 1
            opp = 3 - player
            cur_ag = p1_ag if player == 1 else p2_ag

            # Encode position cleanly via ag_main
            code, _, _, _, _, stocks = ag_main.encode(board, reserves, 1)
            if ply <= 4:
                canon_c, _ = canonicalize_state(code, obs_idx)
                s_cur = stocks[0] if player == 1 else stocks[1]
                s_oth = stocks[1] if player == 1 else stocks[0]
                early_counts.append((canon_c, s_cur, s_oth, player, rem_size, orbit))

            if ply >= 2:
                game_states.append((code, obs_bit, stocks[0], stocks[1], player, ply, orbit))

            # Use diversification on early plies when cur_ag is TunableJuliaAgent
            if isinstance(cur_ag, TunableJuliaAgent) and ply < rand_plies and rng.random() < 0.75:
                mv = cur_ag.step(board, reserves, player, opp, random_top_k=rand_top_k)
            else:
                mv = cur_ag.step(board, reserves, player, opp)

            if mv is None:
                ply += 1
                continue
            execute_move(board, reserves, player, mv)
            ply += 1

        if winner == 0:
            outcome_p1 = 0.5
            draws += 1
        elif winner == 1:
            outcome_p1 = 1.0
            if not swap:
                wins += 1
            else:
                losses += 1
        else:
            outcome_p1 = 0.0
            if swap:
                wins += 1
            else:
                losses += 1

        for st in game_states:
            positions.append((*st, outcome_p1))

    return positions, early_counts, (wins, draws, losses)


def _worker_oracle_batch(args):
    """Evaluate a batch of positions deeply with Depth-6 oracle and extract 240-dim features."""
    batch_items, weights_list, target_depth, time_per_pos = args
    constants.configure_rules(allow_moves=True, win_length=4)
    constants.STEP_TIME_LIMIT = max(2.0, time_per_pos + 0.5)

    ag = TunableJuliaAgent(
        weights=weights_list,
        time_budget=time_per_pos,
        fixed_depth=target_depth,
        even_depth_commit=True,
    )
    ag.allow_moves = True
    ag.win_length = 4
    ag.active_wins = ag.wins[4]
    ag.active_near = ag.near[4]

    rows_X = []
    rows_score = []
    rows_depth = []
    rows_outcome_to_move = []
    rows_orbit = []
    rows_rem_res = []

    for code, obs_bit, sp1, sp2, player, ply, orbit, outcome_p1 in batch_items:
        # Reset per-position search caches (keep eval_cache warm for similar positions!)
        ag.table.clear()
        ag.killer_moves.clear()
        ag.history = {1: {}, 2: {}}
        ag.obstacle = obs_bit
        ag.obs_idx = obs_bit.bit_length() - 1
        ag.cur_pst = ag.pst_luts[ag.obs_idx]
        ag.open_squares = ag.full ^ obs_bit
        ag.active_lines = tuple(l for l in ag.lines[4] if not (l & obs_bit))
        ag.nodes = 0
        ag.root_ply = ply

        # Decode mine, theirs, sizes from 96-bit code
        p1_m = p2_m = s0 = s1 = s2 = 0
        for i in range(16):
            bit = BITS[i]
            if bit & obs_bit:
                continue
            st = (code >> (6 * i)) & 63
            if not st:
                continue
            ow, sz, _ = ag.top[st]
            if ow:
                if sz == 0: s0 |= bit
                elif sz == 1: s1 |= bit
                else: s2 |= bit
                if ow == 1: p1_m |= bit
                else: p2_m |= bit

        mine, theirs = (p1_m, p2_m) if player == 1 else (p2_m, p1_m)
        stock, other_stock = (sp1, sp2) if player == 1 else (sp2, sp1)
        sizes = (s0, s1, s2)

        # Skip immediate 1-ply mate positions (noise-free static positional calibration works best on quiet/tactical non-trivial states)
        if ag.active_wins[mine] or ag.active_wins[theirs]:
            continue
        if ag.winning_move(code, mine, theirs, sizes, stock, player) is not None:
            continue

        ag.deadline = time.perf_counter() + time_per_pos
        last_even_score = None
        last_depth = 0
        last_score = None

        max_d = min(target_depth, constants.MAX_PLIES - ply)
        for d in range(1, max_d + 1):
            try:
                sc, mv = ag.search(code, mine, theirs, sizes, stock, other_stock, player, ply, d, -math.inf, math.inf)
                if mv is not None:
                    last_depth = d
                    last_score = sc
                    if (d & 1) == 0:
                        last_even_score = sc
                    if abs(sc) >= 9_990_000:
                        last_even_score = sc
                        break
            except Exception:
                break

        used_score = last_even_score if last_even_score is not None else last_score
        if used_score is None or last_depth < 2:
            continue

        # Clamp extreme mate scores smoothly for logistic probability mapping
        if used_score >= 9_990_000:
            clamped = 50_000.0
        elif used_score <= -9_990_000:
            clamped = -50_000.0
        else:
            clamped = float(max(-50_000, min(50_000, used_score)))

        phi = extract_features(code, obs_bit, sp1, sp2, player, allow_moves=True)
        rem_res = (
            (sp1 & 3) + ((sp1 >> 2) & 3) + (sp1 >> 4)
            + (sp2 & 3) + ((sp2 >> 2) & 3) + (sp2 >> 4)
        )
        outcome_to_move = outcome_p1 if player == 1 else (1.0 - outcome_p1)

        rows_X.append(phi)
        rows_score.append(clamped)
        rows_depth.append(last_depth)
        rows_outcome_to_move.append(outcome_to_move)
        rows_orbit.append(orbit)
        rows_rem_res.append(rem_res)

    if not rows_X:
        return None
    return (
        np.vstack(rows_X).astype(np.float32),
        np.array(rows_score, dtype=np.float32),
        np.array(rows_depth, dtype=np.int16),
        np.array(rows_outcome_to_move, dtype=np.float32),
        np.array(rows_orbit, dtype=np.int8),
        np.array(rows_rem_res, dtype=np.int8),
    )


def _worker_match_batch(args):
    """Play paired seat-swapped games between Agent A (Tunable) and Agent B (Tunable or registry)."""
    pairs_list, weights_a, book_a, time_a, depth_a, spec_b, weights_b, book_b, time_b, depth_b = args
    constants.configure_rules(allow_moves=True, win_length=4)

    w_a = d_a = l_a = 0
    a_p1_w = a_p2_w = 0
    times_a = []
    times_b = []

    for seed, _, _ in pairs_list:
        for swap in (False, True):
            board, reserves, _, _ = new_game(seed)
            ag_a = TunableJuliaAgent(
                weights=weights_a,
                opening_book=book_a,
                time_budget=time_a,
                fixed_depth=depth_a,
                even_depth_commit=True,
            )
            if spec_b == "tunable":
                ag_b = TunableJuliaAgent(
                    weights=weights_b,
                    opening_book=book_b,
                    time_budget=time_b,
                    fixed_depth=depth_b,
                    even_depth_commit=True,
                )
            else:
                ag_b = AGENT_REGISTRY[spec_b]()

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
                    times_a.append(dt)
                else:
                    times_b.append(dt)
                if mv is not None:
                    execute_move(board, reserves, player, mv)
                ply += 1

            a_seat = 2 if swap else 1
            if winner == 0:
                d_a += 1
            elif winner == a_seat:
                w_a += 1
                if a_seat == 1:
                    a_p1_w += 1
                else:
                    a_p2_w += 1
            else:
                l_a += 1

            del ag_a, ag_b, p1, p2
            gc.collect()

    return w_a, d_a, l_a, a_p1_w, a_p2_w, times_a, times_b


def _worker_book_batch(args):
    """Deeply evaluate canonical opening positions (Depth 6..8) for Opening Book."""
    items, weights_list, target_depth, time_per_pos = args
    constants.configure_rules(allow_moves=True, win_length=4)
    constants.STEP_TIME_LIMIT = max(10.0, time_per_pos + 1.0)

    ag = TunableJuliaAgent(
        weights=weights_list,
        time_budget=time_per_pos,
        fixed_depth=target_depth,
        even_depth_commit=True,
    )
    ag.allow_moves = True
    ag.win_length = 4
    ag.active_wins = ag.wins[4]
    ag.active_near = ag.near[4]

    results = []
    for canon_code, stock, other_stock, player, orbit in items:
        canon_obs_idx = (0, 1, 5)[orbit]
        obs_bit = BITS[canon_obs_idx]
        ag.table.clear()
        ag.killer_moves.clear()
        ag.history = {1: {}, 2: {}}
        ag.obstacle = obs_bit
        ag.obs_idx = canon_obs_idx
        ag.cur_pst = ag.pst_luts[canon_obs_idx]
        ag.open_squares = ag.full ^ obs_bit
        ag.active_lines = tuple(l for l in ag.lines[4] if not (l & obs_bit))
        ag.nodes = 0
        ag.root_ply = 0

        mine = theirs = s0 = s1 = s2 = 0
        for i in range(16):
            if i == canon_obs_idx:
                continue
            st = (canon_code >> (6 * i)) & 63
            if not st:
                continue
            ow, sz, _ = ag.top[st]
            if ow:
                bit = BITS[i]
                if sz == 0: s0 |= bit
                elif sz == 1: s1 |= bit
                else: s2 |= bit
                if ow == player: mine |= bit
                else: theirs |= bit

        sizes = (s0, s1, s2)
        win = ag.winning_move(canon_code, mine, theirs, sizes, stock, player)
        if win is not None:
            results.append(((canon_code, stock, other_stock, player), win, 99))
            continue

        ag.deadline = time.perf_counter() + time_per_pos
        best_mv = None
        even_mv = None
        best_d = 0
        for d in range(1, target_depth + 1):
            ag.root_preferred_val = None
            try:
                sc, mv = ag.search(canon_code, mine, theirs, sizes, stock, other_stock, player, 0, d, -math.inf, math.inf)
                if mv is not None:
                    best_d = d
                    if abs(sc) >= 9_990_000:
                        best_mv = mv
                        break
                    if (d & 1) == 0:
                        even_mv = mv
                        best_mv = mv
                    elif even_mv is None:
                        best_mv = mv
                    elif mv != even_mv and ag.root_preferred_val is not None:
                        if ag.root_preferred_val <= -9_990_000 or (sc - ag.root_preferred_val) >= 3500:
                            even_mv = mv
                            best_mv = mv
            except Exception:
                break

        if best_mv is not None and best_d >= 4:
            results.append(((canon_code, stock, other_stock, player), best_mv, best_d))

    return results


# ---------------------------------------------------------------------------
# Stage 3: Texel / Oracle Logistic Fitting with Cross-Validation
# ---------------------------------------------------------------------------
def fit_weights_texel(
    X: np.ndarray,
    oracle_scores: np.ndarray,
    outcomes: np.ndarray,
    w_init: np.ndarray,
    logger: PipelineLogger,
    oracle_blend: float = 0.80,
) -> tuple[np.ndarray, dict]:
    """Fit 240 linear evaluation weights with bounded L-BFGS-B, learnable temperature, and CV L2."""
    K_SCALE = 3200.0
    p_oracle = 1.0 / (1.0 + np.exp(-np.clip(oracle_scores / K_SCALE, -20.0, 20.0)))
    y = oracle_blend * p_oracle + (1.0 - oracle_blend) * outcomes

    w_prior = w_init.copy()
    n = len(y)
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    n_val = min(n // 4, max(200, int(0.15 * n))) if n > 40 else max(1, n // 5)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    X_tr, y_tr = X[tr_idx].astype(np.float64), y[tr_idx].astype(np.float64)
    X_val, y_val = X[val_idx].astype(np.float64), y[val_idx].astype(np.float64)

    # Box bounds (in units of K_SCALE) prevent collinear sign inversions
    bounds = []
    for i in range(NUM_FEATURES):
        if i in (0, 20): bounds.append((50.0 / K_SCALE, 350.0 / K_SCALE))
        elif i in (1, 21): bounds.append((130.0 / K_SCALE, 650.0 / K_SCALE))
        elif i in (2, 22): bounds.append((300.0 / K_SCALE, 1200.0 / K_SCALE))
        elif i in (3, 23): bounds.append((60.0 / K_SCALE, 450.0 / K_SCALE))
        elif i in (4, 24): bounds.append((150.0 / K_SCALE, 800.0 / K_SCALE))
        elif i in (5, 25): bounds.append((350.0 / K_SCALE, 1500.0 / K_SCALE))
        elif i in (6, 26): bounds.append((100.0 / K_SCALE, 1500.0 / K_SCALE))
        elif i in (7, 8, 9, 27, 28, 29): bounds.append((0.0, 800.0 / K_SCALE))
        elif i in (10, 30): bounds.append((500.0 / K_SCALE, 4000.0 / K_SCALE))
        elif i in (11, 12, 31, 32): bounds.append((50.0 / K_SCALE, 2000.0 / K_SCALE))
        elif i in (13, 33): bounds.append((1500.0 / K_SCALE, 12000.0 / K_SCALE))
        elif i in (14, 34): bounds.append((500.0 / K_SCALE, 6000.0 / K_SCALE))
        elif i in (15, 35): bounds.append((0.0, 1200.0 / K_SCALE))
        elif i in (16, 36): bounds.append((200.0 / K_SCALE, 5000.0 / K_SCALE))
        elif i in (17, 37): bounds.append((1000.0 / K_SCALE, 8000.0 / K_SCALE))
        elif i in (18, 38): bounds.append((4000.0 / K_SCALE, 20000.0 / K_SCALE))
        elif i in (19, 39): bounds.append((-150.0 / K_SCALE, 800.0 / K_SCALE))
        elif i in (40, 41): bounds.append((-400.0 / K_SCALE, 400.0 / K_SCALE))
        else: bounds.append((-900.0 / K_SCALE, 900.0 / K_SCALE))
    bounds.append((math.log(0.15), math.log(2.5)))

    reg_candidates = [
        (5e-5, 5e-4),
        (2e-4, 2e-3),
        (8e-4, 6e-3),
        (2e-3, 2e-2),
    ]

    def fit_once(X_data, y_data, reg_global, reg_pst, maxiter=300):
        reg_vec = np.empty(NUM_FEATURES, dtype=np.float64)
        reg_vec[:42] = reg_global
        reg_vec[42:] = reg_pst
        theta0 = np.append(w_prior / K_SCALE, 0.0)
        prior_scaled = w_prior / K_SCALE

        def loss_and_grad(params):
            th = params[:NUM_FEATURES]
            alpha = math.exp(float(params[NUM_FEATURES]))
            raw = X_data @ th
            z = np.clip(alpha * raw, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            eps = 1e-12
            bce = -np.mean(y_data * np.log(p + eps) + (1.0 - y_data) * np.log(1.0 - p + eps))
            diff = th - prior_scaled
            reg = 0.5 * np.sum(reg_vec * (diff * diff))
            err = (p - y_data) / len(y_data)
            g_th = alpha * (X_data.T @ err) + reg_vec * diff
            g_log_a = float(np.dot(err, z))
            return bce + reg, np.append(g_th, g_log_a)

        res = minimize(loss_and_grad, theta0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": maxiter})
        return res.x[:NUM_FEATURES] * K_SCALE, math.exp(float(res.x[NUM_FEATURES]))

    def eval_bce(X_data, y_data, w_vec, alpha=1.0):
        z = np.clip(alpha * (X_data @ w_vec) / K_SCALE, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-12
        return float(-np.mean(y_data * np.log(p + eps) + (1.0 - y_data) * np.log(1.0 - p + eps)))

    base_val_loss = eval_bce(X_val, y_val, w_init, 1.0)
    best_cfg = reg_candidates[1]
    best_val_loss = float("inf")

    for rg, rp in reg_candidates:
        w_cand, a_cand = fit_once(X_tr, y_tr, rg, rp, maxiter=200)
        vl = eval_bce(X_val, y_val, w_cand, a_cand)
        logger.log(f"  CV reg=(global={rg:.1e}, pst={rp:.1e}) -> val_bce={vl:.6f} alpha={a_cand:.3f} (baseline={base_val_loss:.6f})")
        if vl < best_val_loss:
            best_val_loss = vl
            best_cfg = (rg, rp)

    w_final, a_final = fit_once(X.astype(np.float64), y.astype(np.float64), best_cfg[0], best_cfg[1], maxiter=350)
    w_final = np.clip(w_final, -30_000.0, 30_000.0)
    w_final[18] = max(w_final[18], w_final[17] * 1.4, 6000.0)
    w_final[38] = max(w_final[38], w_final[37] * 1.4, 6000.0)

    metrics = {
        "n_samples": int(n),
        "baseline_val_bce": base_val_loss,
        "best_val_bce": best_val_loss,
        "best_reg": best_cfg,
        "alpha": a_final,
    }
    return w_final, metrics


# ---------------------------------------------------------------------------
# Stage 5: Self-Contained Student Agent Exporter + Validator
# ---------------------------------------------------------------------------
def export_student_agent(
    out_path: str,
    agent_reg_name: str,
    class_display_name: str,
    weights: np.ndarray,
    opening_book: dict,
    time_budget: float,
    metadata: dict,
    even_depth_commit: bool = False,
) -> int:
    """Export standalone, validate_submission-compliant student_agent_julia11.py."""
    w_int = [int(round(float(v))) for v in weights]
    # Pack opening book compactly via struct/pickle + zlib + base64
    book_payload = base64.b85encode(zlib.compress(pickle.dumps(opening_book, protocol=4), level=9)).decode("ascii")

    # Split base85 string cleanly across lines for readability
    chunk_size = 110
    book_chunks = "\n    ".join(repr(book_payload[i:i + chunk_size]) for i in range(0, len(book_payload), chunk_size))
    if not book_chunks:
        book_chunks = '""'

    code_text = f'''"""Student agent: {agent_reg_name}

Trained & optimized PVS bitboard engine ({metadata.get("summary", "tuned weights + canonical opening book")}):
1. Same ultra-fast 96-bit bitboard, lossless PVS, staged move ordering, opponent-only quiescence, & 524K TT/eval cache
2. Even-depth move commitment at {time_budget:.2f}s budget (eliminating odd-ply horizon optimism)
3. Learned Tapered Evaluation (Early/Mid/Late phase interpolation, learned Tempo & Trapped-Piece features)
4. Learned Canonical 3-Orbit Obstacle-Specific & Phase-Specific Piece-Square Table (precomputed O(1) half-board LUTs)
5. Compressed D4-Canonical Depth-6/8 Opening Book ({len(opening_book)} entries, decoded in __init__)
"""
from __future__ import annotations

import base64
from math import inf
import pickle
from time import perf_counter
import zlib

import constants
from agents.agent import Agent
from helpers import LINES, Move
from store import register_agent

MATE_SCORE = 10_000_000
TABLE_LIMIT = 262_144
EVAL_CACHE_LIMIT = 262_144
EXACT, LOWER, UPPER = 0, 1, 2
TIME_BUDGET = {time_budget:.2f}
EVEN_DEPTH_COMMIT = {bool(even_depth_commit)!r}

WEIGHTS_INT = {tuple(w_int)!r}

HB_INDEX = {{
    (1, 0): 6, (1, 1): 7, (1, 2): 8, (1, 3): 9,
    (2, 0): 10, (2, 1): 11, (2, 2): 12,
    (3, 0): 13, (3, 1): 14,
}}

T_INV = (0, 3, 2, 1, 4, 5, 6, 7)

BOOK_B85 = (
    {book_chunks}
)


class SearchTimeout(Exception):
    """Raised when the step time budget is exhausted."""
    pass


def _apply_rc(r: int, c: int, t: int) -> tuple[int, int]:
    if t == 0: return r, c
    if t == 1: return c, 3 - r
    if t == 2: return 3 - r, 3 - c
    if t == 3: return 3 - c, r
    if t == 4: return c, r
    if t == 5: return r, 3 - c
    if t == 6: return 3 - c, 3 - r
    return 3 - r, c


@register_agent("{agent_reg_name}")
class StudentAgent(Agent):
    """Tuned PVS bitboard engine with obstacle-specific PST and D4-canonical opening book."""

    def __init__(self):
        super().__init__()
        self.name = "{class_display_name}"
        self.turn_count = 0
        self.completed_depth = 0
        self.root_ply = 0
        self.root_preferred_val = None
        self.table = {{}}
        self.eval_cache = {{}}
        self.history = {{1: {{}}, 2: {{}}}}
        self.killer_moves = {{}}
        self.nodes = 0

        self.cells = tuple((r, c) for r in range(constants.BOARD_SIZE) for c in range(constants.BOARD_SIZE))
        self.bits = tuple(1 << i for i in range(16))
        self.full = (1 << 16) - 1
        self.centrality = tuple(min(r, 3 - r) + min(c, 3 - c) for r, c in self.cells)
        indexes = {{cell: i for i, cell in enumerate(self.cells)}}
        self.lines = {{
            length: tuple(sum(self.bits[indexes[cell]] for cell in line) for line in lines)
            for length, lines in LINES.items()
        }}

        # Precompute D4 symmetry transforms & 3-orbit obstacle mapping
        self.cell_map = tuple(
            tuple(_apply_rc(idx // 4, idx % 4, t)[0] * 4 + _apply_rc(idx // 4, idx % 4, t)[1] for idx in range(16))
            for t in range(8)
        )
        orbit_canon = (0, 1, 5)
        orbit_self_sym = ((0, 4), (0,), (0, 4))
        canon_to_sym = {{}}
        next_sym = 0
        for orb in range(3):
            c_obs = orbit_canon[orb]
            seen = set()
            for cidx in range(16):
                if cidx == c_obs or cidx in seen:
                    continue
                grp = sorted({{self.cell_map[t][cidx] for t in orbit_self_sym[orb]}})
                for g in grp:
                    seen.add(g)
                    canon_to_sym[(orb, g)] = next_sym
                next_sym += 1

        self.obs_transforms = []
        raw_to_sym = []
        for obs in range(16):
            r, c = divmod(obs, 4)
            if r in (0, 3) and c in (0, 3):
                orb, target = 0, 0
            elif r in (1, 2) and c in (1, 2):
                orb, target = 2, 5
            else:
                orb, target = 1, 1
            ts = tuple(t for t in range(8) if self.cell_map[t][obs] == target)
            self.obs_transforms.append(ts)
            prim = ts[0]
            raw_to_sym.append(tuple(
                -1 if ci == obs else canon_to_sym[(orb, self.cell_map[prim][ci])]
                for ci in range(16)
            ))
        self.obs_transforms = tuple(self.obs_transforms)

        # Precompute half-board PST lookup tables for all 16 obstacles
        w = WEIGHTS_INT
        pst_luts = []
        for obs in range(16):
            rts = raw_to_sym[obs]
            elo, ehi, llo, lhi = [], [], [], []
            for sz in range(3):
                ec = [0 if rts[i] < 0 else w[42 + sz * 33 + rts[i]] for i in range(16)]
                lc = [0 if rts[i] < 0 else w[42 + 99 + sz * 33 + rts[i]] for i in range(16)]
                t_elo, t_ehi, t_llo, t_lhi = [0] * 256, [0] * 256, [0] * 256, [0] * 256
                for byte in range(256):
                    sel = seh = sll = slh = 0
                    for b in range(8):
                        if (byte >> b) & 1:
                            sel += ec[b]
                            sll += lc[b]
                            seh += ec[b + 8]
                            slh += lc[b + 8]
                    t_elo[byte], t_ehi[byte], t_llo[byte], t_lhi[byte] = sel, seh, sll, slh
                elo.append(tuple(t_elo))
                ehi.append(tuple(t_ehi))
                llo.append(tuple(t_llo))
                lhi.append(tuple(t_lhi))
            pst_luts.append((tuple(elo), tuple(ehi), tuple(llo), tuple(lhi)))
        self.pst_luts = tuple(pst_luts)

        # Stack decoders
        top_table, buried_table = [], []
        for stack in range(64):
            high, mid, low = (stack >> 4) & 3, (stack >> 2) & 3, stack & 3
            if high:
                owner, size, below = high, 2, stack & 15
                bp1 = (1 if mid == 1 else 0) + (1 if low == 1 else 0)
                bp2 = (1 if mid == 2 else 0) + (1 if low == 2 else 0)
            elif mid:
                owner, size, below = mid, 1, stack & 3
                bp1, bp2 = (1 if low == 1 else 0), (1 if low == 2 else 0)
            elif low:
                owner, size, below = low, 0, 0
                bp1 = bp2 = 0
            else:
                owner = size = below = bp1 = bp2 = 0
            top_table.append((owner, size, below))
            buried_table.append((bp1, bp2))
        self.top = tuple(top_table)
        self.buried = tuple(buried_table)

        # Win & Near tables
        self.wins, self.near = {{}}, {{}}
        for length, lines in self.lines.items():
            wins = bytearray(self.full + 1)
            near = [[] for _ in wins]
            for line in lines:
                extras = self.full ^ line
                rest = extras
                while True:
                    wins[line | rest] = 1
                    gaps = line
                    while gaps:
                        gap = gaps & -gaps
                        gaps ^= gap
                        near[(line ^ gap) | rest].append((line, gap))
                    if not rest:
                        break
                    rest = (rest - 1) & extras
            self.wins[length] = wins
            self.near[length] = near

        # Decompress opening book in __init__
        self.opening_book = pickle.loads(zlib.decompress(base64.b85decode(BOOK_B85))) if BOOK_B85 else {{}}
        self.fallback_line_weights = {{3: (0, 600, 4200, 0), 4: (0, 500, 2000, 6800, 0)}}
        self.fallback_blocker = (1000, 385, 148, 57, 22)

    def _canonicalize(self, code: int, obs_idx: int) -> tuple[int, int]:
        best_c = None
        best_t = 0
        for t in self.obs_transforms[obs_idx]:
            if t == 0:
                c = code
            else:
                cmap = self.cell_map[t]
                c = 0
                for i in range(16):
                    st = (code >> (6 * i)) & 63
                    if st:
                        c |= st << (6 * cmap[i])
            if best_c is None or c < best_c:
                best_c = c
                best_t = t
        return best_c, best_t

    def encode(self, board, reserves, player):
        code = obstacle = mine = theirs = s0 = s1 = s2 = 0
        for i, stack in enumerate(cell for row in board.tolist() for cell in row):
            low, mid, high = stack
            packed = low | (mid << 2) | (high << 4)
            code |= packed << (6 * i)
            bit = self.bits[i]
            if low == constants.OBSTACLE:
                obstacle |= bit
                continue
            owner, size, _ = self.top[packed]
            if owner:
                if size == 0: s0 |= bit
                elif size == 1: s1 |= bit
                else: s2 |= bit
                if owner == player: mine |= bit
                else: theirs |= bit
        stocks = tuple(sum(int(reserves[p, s]) << (2 * s) for s in range(3)) for p in (player, 3 - player))
        return code, obstacle, mine, theirs, (s0, s1, s2), stocks

    def winning_move(self, code, mine, theirs, sizes, stock, player):
        for line, gap in self.active_near[mine]:
            if gap & self.obstacle:
                continue
            dest = gap.bit_length() - 1
            stack = (code >> (6 * dest)) & 63
            lowest = self.top[stack][1] + 1 if stack else 0
            for size in range(lowest, 3):
                if (stock >> (2 * size)) & 3:
                    return -1, dest, size
                if self.allow_moves:
                    sources = mine & sizes[size]
                    while sources:
                        bit = sources & -sources
                        sources ^= bit
                        src = bit.bit_length() - 1
                        below = (code >> (6 * src)) & ((1 << (2 * size)) - 1)
                        revealed = self.top[below][0]
                        if revealed == player:
                            return src, dest, size
                        if bit & line:
                            continue
                        if not revealed or not self.active_wins[(theirs & ~gap) | bit]:
                            return src, dest, size
        return None

    def evaluate(self, code, mine, theirs, sizes, stock, other_stock, player):
        if self.win_length != 4:
            return self._evaluate_fallback(code, mine, theirs, sizes, stock, other_stock, player)

        rem_res = (
            (stock & 3) + ((stock >> 2) & 3) + (stock >> 4)
            + (other_stock & 3) + ((other_stock >> 2) & 3) + (other_stock >> 4)
        )
        if rem_res > 16:
            rem_res = 16
        late_res = 16 - rem_res

        cache_key = (code, stock, other_stock) if player == 1 else (code, other_stock, stock)
        w = WEIGHTS_INT
        tempo = (w[40] * rem_res + w[41] * late_res) >> 4

        cached = self.eval_cache.get(cache_key)
        if cached is not None:
            return (cached if player == 1 else -cached) + tempo

        s0, s1, s2 = sizes
        allow_moves = self.allow_moves
        top = self.top
        buried = self.buried
        active_lines = self.active_lines
        elo, ehi, llo, lhi = self.cur_pst

        buried_diff = 0
        covered = s1 | s2
        while covered:
            b = covered & -covered
            covered ^= b
            st = (code >> (6 * (b.bit_length() - 1))) & 63
            bp1, bp2 = buried[st]
            if b & mine:
                buried_diff += bp2 if player == 1 else bp1
            else:
                buried_diff -= bp1 if player == 1 else bp2

        early_total = w[19] * buried_diff
        late_total = w[39] * buried_diff

        for owned, opposing, reserve, side, sign in (
            (mine, theirs, stock, player, 1),
            (theirs, mine, other_stock, 3 - player, -1),
        ):
            res_small = reserve & 3
            res_med = (reserve >> 2) & 3
            res_large = reserve >> 4

            m0, m1, m2 = owned & s0, owned & s1, owned & s2
            c0, c1, c2 = m0.bit_count(), m1.bit_count(), m2.bit_count()

            e_score = (
                w[0] * res_small + w[1] * res_med + w[2] * res_large
                + w[3] * c0 + w[4] * c1 + w[5] * c2
                + elo[0][m0 & 255] + ehi[0][m0 >> 8]
                + elo[1][m1 & 255] + ehi[1][m1 >> 8]
                + elo[2][m2 & 255] + ehi[2][m2 >> 8]
            )
            l_score = (
                w[20] * res_small + w[21] * res_med + w[22] * res_large
                + w[23] * c0 + w[24] * c1 + w[25] * c2
                + llo[0][m0 & 255] + lhi[0][m0 >> 8]
                + llo[1][m1 & 255] + lhi[1][m1 >> 8]
                + llo[2][m2 & 255] + lhi[2][m2 >> 8]
            )

            threats = 0
            avail_large = res_large + (c2 if allow_moves else 0)
            avail_med = res_med + (c1 if allow_moves else 0)

            for line in active_lines:
                held = owned & line
                if not held:
                    continue
                gaps = line ^ held
                blockers = opposing & gaps
                if blockers & s2:
                    continue
                med_blockers = (blockers & s1).bit_count()
                if med_blockers > avail_large:
                    continue
                small_blockers = (blockers & s0).bit_count()
                if med_blockers + small_blockers > avail_large + avail_med:
                    continue

                hb_off = HB_INDEX.get((held.bit_count(), blockers.bit_count()))
                if hb_off is not None:
                    e_score += w[hb_off]
                    l_score += w[20 + hb_off]

                lc = (held & s2).bit_count()
                if lc:
                    e_score += w[15] * lc
                    l_score += w[35] * lc

                if not (gaps & (gaps - 1)) and gaps:
                    dest = gaps.bit_length() - 1
                    ds = (code >> (6 * dest)) & 63
                    dh = top[ds][1] if ds else -1
                    lr = 2 if res_large else (1 if res_med else (0 if res_small else -1))
                    ct = lr > dh
                    if not ct and allow_moves:
                        for mask in sizes[dh + 1:]:
                            if owned & ~line & mask:
                                ct = True
                                break
                    if ct:
                        threats |= gaps
                    if blockers and allow_moves:
                        below = ds & ((1 << (2 * dh)) - 1)
                        if top[below][0] == side:
                            e_score += w[16]
                            l_score += w[36]

            tc = threats.bit_count()
            if tc >= 2:
                e_score += w[18]
                l_score += w[38]
            elif tc == 1:
                e_score += w[17]
                l_score += w[37]

            early_total += sign * e_score
            late_total += sign * l_score

        sym_total = (early_total * rem_res + late_total * late_res) >> 4
        if len(self.eval_cache) < EVAL_CACHE_LIMIT:
            self.eval_cache[cache_key] = sym_total if player == 1 else -sym_total
        return sym_total + tempo

    def _evaluate_fallback(self, code, mine, theirs, sizes, stock, other_stock, player):
        cache_key = (code, stock, other_stock) if player == 1 else (code, other_stock, stock)
        cached = self.eval_cache.get(cache_key)
        if cached is not None:
            return cached if player == 1 else -cached
        total = 0
        s0, s1, s2 = sizes
        weights = self.fallback_line_weights[self.win_length]
        bf = self.fallback_blocker
        for owned, opposing, reserve, side, sign in (
            (mine, theirs, stock, player, 1),
            (theirs, mine, other_stock, 3 - player, -1),
        ):
            res_small = reserve & 3
            res_med = (reserve >> 2) & 3
            res_large = reserve >> 4
            score = (
                100 * res_small + 220 * res_med + 480 * res_large
                + 140 * (owned & s0).bit_count()
                + 320 * (owned & s1).bit_count()
                + 600 * (owned & s2).bit_count()
            )
            threats = 0
            avail_large = res_large + ((owned & s2).bit_count() if self.allow_moves else 0)
            avail_med = res_med + ((owned & s1).bit_count() if self.allow_moves else 0)
            for line in self.active_lines:
                held = owned & line
                if not held:
                    continue
                gaps = line ^ held
                blockers = opposing & gaps
                if blockers & s2:
                    continue
                mb = (blockers & s1).bit_count()
                if mb > avail_large:
                    continue
                sb = (blockers & s0).bit_count()
                if mb + sb > avail_large + avail_med:
                    continue
                val = weights[held.bit_count()] + 450 * (held & s2).bit_count()
                score += (val * bf[blockers.bit_count()]) // 1000
                if not (gaps & (gaps - 1)) and gaps:
                    dest = gaps.bit_length() - 1
                    ds = (code >> (6 * dest)) & 63
                    dh = self.top[ds][1] if ds else -1
                    lr = 2 if res_large else (1 if res_med else (0 if res_small else -1))
                    ct = lr > dh
                    if not ct and self.allow_moves:
                        for mask in sizes[dh + 1:]:
                            if owned & ~line & mask:
                                ct = True
                                break
                    if ct:
                        threats |= gaps
                    if blockers and self.allow_moves:
                        below = ds & ((1 << (2 * dh)) - 1)
                        if self.top[below][0] == side:
                            score += 2400
            tc = threats.bit_count()
            score += 12000 if tc >= 2 else (4200 * tc)
            total += sign * score
        if len(self.eval_cache) < EVAL_CACHE_LIMIT:
            self.eval_cache[cache_key] = total if player == 1 else -total
        return total

    def generate_captures(self, mine, theirs, sizes, stock):
        moves = []
        s0, s1, _ = sizes
        opp_s0, opp_s1 = theirs & s0, theirs & s1
        targets_by_size = (0, opp_s0, opp_s0 | opp_s1)
        allow_moves = self.allow_moves
        centrality = self.centrality
        for size in (2, 1):
            targets = targets_by_size[size]
            if not targets:
                continue
            sources = mine & sizes[size] if allow_moves else 0
            place = (stock >> (2 * size)) & 3
            rem_targets = targets
            while rem_targets:
                gap = rem_targets & -rem_targets
                rem_targets ^= gap
                dest = gap.bit_length() - 1
                victim_size = 1 if (gap & opp_s1) else 0
                if place:
                    moves.append(((victim_size << 8) + 64 + (centrality[dest] << 2) + (2 - size), -1, dest, size))
                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    moves.append(((victim_size << 8) + (centrality[dest] << 2) + (2 - size), bit.bit_length() - 1, dest, size))
        if len(moves) > 1:
            moves.sort(reverse=True)
        return moves

    def generate_ordered(self, mine, theirs, sizes, stock, threat, k0, k1, history_map, exclude=None):
        s0, s1, s2 = sizes
        destinations = self.open_squares & ~(s0 | s1 | s2)
        allow_moves = self.allow_moves
        centrality = self.centrality
        threat_dest = threat[1] if threat is not None else -1
        threat_src = threat[0] if threat is not None else -1

        scored = []
        for size in range(3):
            sources = mine & sizes[size] if allow_moves else 0
            place = (stock >> (2 * size)) & 3
            targets = destinations
            while targets:
                gap = targets & -targets
                targets ^= gap
                dest = gap.bit_length() - 1
                is_threat_block = (dest == threat_dest or dest == threat_src)
                if gap & theirs:
                    victim_bonus = 90_000 if (gap & s1) else 75_000
                elif gap & mine:
                    victim_bonus = -25_000
                else:
                    victim_bonus = 0
                base = (2_000_000 if is_threat_block else 0) + victim_bonus + centrality[dest] * 200 + size * 100
                if place:
                    m = (-1, dest, size)
                    if m != exclude:
                        sc = base + 8_000 + history_map.get(m, 0)
                        if m == k0: sc += 1_000_000
                        elif m == k1: sc += 500_000
                        scored.append((sc, m))
                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    m = (bit.bit_length() - 1, dest, size)
                    if m != exclude:
                        sc = base + history_map.get(m, 0)
                        if m == k0: sc += 1_000_000
                        elif m == k1: sc += 500_000
                        scored.append((sc, m))
            destinations |= sizes[size]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    def generate_raw(self, mine, sizes, stock):
        moves = []
        s0, s1, s2 = sizes
        destinations = self.open_squares & ~(s0 | s1 | s2)
        allow_moves = self.allow_moves
        for size in range(3):
            sources = mine & sizes[size] if allow_moves else 0
            place = (stock >> (2 * size)) & 3
            targets = destinations
            while targets:
                gap = targets & -targets
                targets ^= gap
                dest = gap.bit_length() - 1
                if place:
                    moves.append((-1, dest, size))
                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    moves.append((bit.bit_length() - 1, dest, size))
            destinations |= sizes[size]
        return moves

    def quiescence(self, code, mine, theirs, sizes, stock, other_stock, player, ply, alpha, beta, q_depth=2):
        self.nodes += 1
        if (self.nodes & 127) == 0 and perf_counter() >= self.deadline:
            raise SearchTimeout
        mate = MATE_SCORE - ply
        if self.active_wins[mine]:
            return mate
        if self.active_wins[theirs]:
            return -mate
        stand_pat = self.evaluate(code, mine, theirs, sizes, stock, other_stock, player)
        if stand_pat >= beta:
            return beta
        if stand_pat > alpha:
            alpha = stand_pat
        if q_depth <= 0:
            return stand_pat
        tactical_moves = self.generate_captures(mine, theirs, sizes, stock)
        if not tactical_moves:
            return stand_pat

        s0, s1, s2 = sizes
        opp = 3 - player
        bits = self.bits
        top = self.top
        active_wins = self.active_wins

        for _, src, dest, size in tactical_moves:
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
            if size == 0: cs0 |= dest_bit
            elif size == 1: cs1 |= dest_bit
            else: cs2 |= dest_bit
            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            child_theirs = theirs & not_dest
            remaining = stock
            if src < 0:
                remaining -= 1 << (2 * size)
            else:
                source_bit = bits[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0: cs0 ^= source_bit
                elif size == 1: cs1 ^= source_bit
                else: cs2 ^= source_bit
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = top[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            continue
                if revealed:
                    if revealed_size == 0: cs0 |= source_bit
                    elif revealed_size == 1: cs1 |= source_bit
                    else: cs2 |= source_bit
            score = -self.quiescence(
                child_code, child_theirs, child_mine, (cs0, cs1, cs2),
                other_stock, remaining, opp, ply + 1, -beta, -alpha, q_depth - 1
            )
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    def search(self, code, mine, theirs, sizes, stock, other_stock, player, ply, depth, alpha, beta):
        self.nodes += 1
        if (self.nodes & 63) == 0 and perf_counter() >= self.deadline:
            raise SearchTimeout
        mate = MATE_SCORE - ply
        if self.active_wins[mine]:
            return mate, None
        if self.active_wins[theirs]:
            return -mate, None
        if ply >= constants.MAX_PLIES:
            return 0, None

        key = (code, stock, other_stock, player)
        entry = self.table.get(key)
        preferred = None
        if entry:
            entry_depth, entry_value, bound, preferred = entry
            if abs(entry_value) > MATE_SCORE - constants.MAX_PLIES:
                entry_value = (entry_value - ply) if entry_value > 0 else (entry_value + ply)
            if entry_depth >= depth:
                if bound == EXACT: return entry_value, preferred
                if bound == LOWER and entry_value >= beta: return entry_value, preferred
                if bound == UPPER and entry_value <= alpha: return entry_value, preferred

        win = self.winning_move(code, mine, theirs, sizes, stock, player)
        if win is not None:
            return mate - 1, win

        if depth == 0:
            val = self.quiescence(code, mine, theirs, sizes, stock, other_stock, player, ply, alpha, beta)
            bound = UPPER if val <= alpha else (LOWER if val >= beta else EXACT)
            norm_val = val
            if abs(val) > MATE_SCORE - constants.MAX_PLIES:
                norm_val = (val + ply) if val > 0 else (val - ply)
            if not entry or entry[0] <= 0:
                if entry or len(self.table) < TABLE_LIMIT:
                    self.table[key] = (0, norm_val, bound, None)
            return val, None

        initial_alpha = alpha
        best_val = -inf
        best_move = None
        opp = 3 - player
        s0, s1, s2 = sizes
        bits = self.bits
        top = self.top
        active_wins = self.active_wins
        killers = self.killer_moves.get(ply, (None, None))
        history_map = self.history[player]
        searched_any = False

        if preferred is not None:
            src, dest, size = preferred
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
            if size == 0: cs0 |= dest_bit
            elif size == 1: cs1 |= dest_bit
            else: cs2 |= dest_bit
            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            child_theirs = theirs & not_dest
            remaining = stock
            illegal_expose = False
            if src < 0:
                remaining -= 1 << (2 * size)
            else:
                source_bit = bits[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0: cs0 ^= source_bit
                elif size == 1: cs1 ^= source_bit
                else: cs2 ^= source_bit
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = top[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            illegal_expose = True
                            val = -mate + 1
                if revealed:
                    if revealed_size == 0: cs0 |= source_bit
                    elif revealed_size == 1: cs1 |= source_bit
                    else: cs2 |= source_bit
            if not illegal_expose:
                val, _ = self.search(
                    child_code, child_theirs, child_mine, (cs0, cs1, cs2),
                    other_stock, remaining, opp, ply + 1, depth - 1, -beta, -alpha
                )
                val = -val
            searched_any = True
            if ply == self.root_ply:
                self.root_preferred_val = val
            best_val = val
            best_move = preferred
            if val > alpha:
                alpha = val
            if alpha >= beta:
                history_map[preferred] = history_map.get(preferred, 0) + depth * depth
                norm_best = best_val
                if abs(best_val) > MATE_SCORE - constants.MAX_PLIES:
                    norm_best = (best_val + ply) if best_val > 0 else (best_val - ply)
                if not entry or depth >= entry[0] or len(self.table) < TABLE_LIMIT:
                    self.table[key] = (depth, norm_best, LOWER, best_move)
                return best_val, best_move

        opponent_threat = self.winning_move(code, theirs, mine, sizes, other_stock, opp)
        ordered_moves = self.generate_ordered(
            mine, theirs, sizes, stock, opponent_threat,
            killers[0], killers[1], history_map, exclude=preferred
        )

        if not ordered_moves and not searched_any:
            if self.allow_moves:
                return -mate, None
            if not self.generate_raw(theirs, sizes, other_stock):
                return 0, None
            val, _ = self.search(code, theirs, mine, sizes, other_stock, stock,
                                 opp, ply + 1, depth - 1, -beta, -alpha)
            return -val, None

        for move in ordered_moves:
            src, dest, size = move
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
            if size == 0: cs0 |= dest_bit
            elif size == 1: cs1 |= dest_bit
            else: cs2 |= dest_bit
            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            child_theirs = theirs & not_dest
            remaining = stock
            illegal_expose = False
            if src < 0:
                remaining -= 1 << (2 * size)
            else:
                source_bit = bits[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0: cs0 ^= source_bit
                elif size == 1: cs1 ^= source_bit
                else: cs2 ^= source_bit
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = top[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            illegal_expose = True
                            val = -mate + 1
                if revealed:
                    if revealed_size == 0: cs0 |= source_bit
                    elif revealed_size == 1: cs1 |= source_bit
                    else: cs2 |= source_bit

            if not illegal_expose:
                child_sizes = (cs0, cs1, cs2)
                if not searched_any:
                    val, _ = self.search(
                        child_code, child_theirs, child_mine, child_sizes,
                        other_stock, remaining, opp, ply + 1, depth - 1, -beta, -alpha
                    )
                    val = -val
                else:
                    val, _ = self.search(
                        child_code, child_theirs, child_mine, child_sizes,
                        other_stock, remaining, opp, ply + 1, depth - 1, -alpha - 1, -alpha
                    )
                    val = -val
                    if alpha < val < beta:
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, depth - 1, -beta, -alpha
                        )
                        val = -val

            searched_any = True
            if val > best_val:
                best_val = val
                best_move = move
            if val > alpha:
                alpha = val
            if alpha >= beta:
                if move != killers[0]:
                    self.killer_moves[ply] = (move, killers[0])
                history_map[move] = history_map.get(move, 0) + depth * depth
                break

        bound = UPPER if best_val <= initial_alpha else (LOWER if best_val >= beta else EXACT)
        norm_best = best_val
        if abs(best_val) > MATE_SCORE - constants.MAX_PLIES:
            norm_best = (best_val + ply) if best_val > 0 else (best_val - ply)

        if not entry or depth >= entry[0] or len(self.table) < TABLE_LIMIT:
            self.table[key] = (depth, norm_best, bound, best_move)

        return best_val, best_move

    def step(self, board, reserves, player, opponent):
        self.deadline = perf_counter() + min(TIME_BUDGET, constants.STEP_TIME_LIMIT - 0.22)
        self.nodes = 0
        self.completed_depth = 0
        self.killer_moves.clear()

        hmap = self.history[player]
        for k in list(hmap):
            v = hmap[k] >> 1
            if v:
                hmap[k] = v
            else:
                del hmap[k]

        ply = 2 * self.turn_count + player - 1
        self.root_ply = ply
        self.turn_count += 1

        code, self.obstacle, mine, theirs, sizes, stocks = self.encode(board, reserves, player)
        obs_idx = self.obstacle.bit_length() - 1
        self.cur_pst = self.pst_luts[obs_idx]
        self.open_squares = self.full ^ self.obstacle
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        self.active_lines = tuple(line for line in self.lines[self.win_length] if not (line & self.obstacle))
        self.active_wins = self.wins[self.win_length]
        self.active_near = self.near[self.win_length]

        win = self.winning_move(code, mine, theirs, sizes, stocks[0], player)
        if win is not None:
            src, dest, size = win
            return Move(None if src < 0 else self.cells[src], self.cells[dest], size)

        moves = self.generate_raw(mine, sizes, stocks[0])
        if not moves:
            return None

        if self.opening_book and self.win_length == 4 and self.allow_moves:
            canon_code, chosen_t = self._canonicalize(code, obs_idx)
            bmove = self.opening_book.get((canon_code, stocks[0], stocks[1], player))
            if bmove is not None:
                inv_map = self.cell_map[T_INV[chosen_t]]
                b_src, b_dest, b_size = bmove
                raw_mv = (-1 if b_src < 0 else inv_map[b_src], inv_map[b_dest], b_size)
                if raw_mv in moves:
                    src, dest, size = raw_mv
                    return Move(None if src < 0 else self.cells[src], self.cells[dest], size)

        best_move = moves[0]
        even_move = None
        max_depth = constants.MAX_PLIES - ply

        for depth in range(1, max_depth + 1):
            self.root_preferred_val = None
            try:
                score, move = self.search(
                    code, mine, theirs, sizes, *stocks,
                    player, ply, depth, -inf, inf
                )
            except SearchTimeout:
                break

            if move is not None:
                self.completed_depth = depth
                if abs(score) >= MATE_SCORE - constants.MAX_PLIES:
                    best_move = move
                    break
                if not EVEN_DEPTH_COMMIT:
                    best_move = move
                elif (depth & 1) == 0:
                    even_move = move
                    best_move = move
                elif even_move is None or depth == max_depth:
                    best_move = move
                elif move != even_move and self.root_preferred_val is not None:
                    if self.root_preferred_val <= -MATE_SCORE + constants.MAX_PLIES or (score - self.root_preferred_val) >= 3500:
                        even_move = move
                        best_move = move

        src, dest, size = best_move
        return Move(None if src < 0 else self.cells[src], self.cells[dest], size)
'''
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(code_text)
    return os.path.getsize(out_path)


# ---------------------------------------------------------------------------
# Stage Helpers
# ---------------------------------------------------------------------------
def stratified_sample_positions(all_positions, target_count: int, seed: int = 42):
    """Deduplicate and sample evenly across all 3 obstacle orbits and 3 game phases."""
    rng = np.random.default_rng(seed)
    buckets = {(orb, ph): [] for orb in range(3) for ph in range(3)}
    seen = set()

    for pos in all_positions:
        code, obs_bit, sp1, sp2, player, ply, orbit, outcome_p1 = pos
        key = (code, obs_bit, sp1, sp2, player)
        if key in seen:
            continue
        seen.add(key)
        rem_res = (
            (sp1 & 3) + ((sp1 >> 2) & 3) + (sp1 >> 4)
            + (sp2 & 3) + ((sp2 >> 2) & 3) + (sp2 >> 4)
        )
        ph = 0 if rem_res >= 10 else (1 if rem_res >= 4 else 2)
        buckets[(orbit, ph)].append(pos)

    per_bucket = max(1, target_count // 9)
    selected = []
    leftovers = []
    for k in sorted(buckets):
        arr = buckets[k]
        if not arr:
            continue
        idx = rng.permutation(len(arr))
        take = min(per_bucket, len(arr))
        for i in idx[:take]:
            selected.append(arr[i])
        for i in idx[take:]:
            leftovers.append(arr[i])

    if len(selected) < target_count and leftovers:
        idx = rng.permutation(len(leftovers))
        need = min(target_count - len(selected), len(leftovers))
        for i in idx[:need]:
            selected.append(leftovers[i])

    rng.shuffle(selected)
    return selected


def run_parallel_selfplay(
    configs_48, n_games: int, weights_list, opp_mix: list[tuple[str, float]],
    fast_limit: float, fixed_depth: int | None, rand_plies: int, rand_top_k: int,
    workers: int, max_sec: float, seed_base: int, logger: PipelineLogger
):
    """Generate n_games across all 48 configs (or stop cleanly if max_sec reached)."""
    t_start = time.time()
    rng = np.random.default_rng(seed_base)
    batch_size = max(4, min(20, n_games // (workers * 3) + 1))

    # Build evenly distributed task batches across all 48 (obs, rem) configs
    tasks = []
    created = 0
    while created < n_games:
        cur_batch = []
        for _ in range(batch_size):
            if created >= n_games:
                break
            cur_batch.append(configs_48[created % 48])
            created += 1
        # Choose opponent type per batch from opp_mix
        r = rng.random()
        cum = 0.0
        opp = opp_mix[-1][0]
        for name, prob in opp_mix:
            cum += prob
            if r <= cum:
                opp = name
                break
        tasks.append((
            cur_batch, weights_list, opp, fast_limit, fixed_depth,
            rand_plies, rand_top_k, int(rng.integers(1_000_000_000))
        ))

    all_positions = []
    early_counter = Counter()
    tot_w = tot_d = tot_l = 0
    done_games = 0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker_selfplay_batch, t) for t in tasks]
        for fut in as_completed(futures):
            pos_list, early_list, (w, d, l) = fut.result()
            all_positions.extend(pos_list)
            for item in early_list:
                early_counter[item] += 1
            tot_w += w
            tot_d += d
            tot_l += l
            done_games += w + d + l
            if (done_games % max(50, batch_size * workers) < batch_size) or done_games == n_games:
                logger.log(f"  Self-play: {done_games}/{n_games} games | W/D/L={tot_w}/{tot_d}/{tot_l} | pos={len(all_positions)} | early_uniq={len(early_counter)}")
            if (time.time() - t_start) >= max_sec or logger.remaining_sec() < 60:
                for rem_f in futures:
                    rem_f.cancel()
                break

    return all_positions, early_counter, (tot_w, tot_d, tot_l)


def run_parallel_oracle(
    positions, weights_list, target_depth: int, time_per_pos: float,
    workers: int, max_sec: float, logger: PipelineLogger
):
    """Evaluate selected positions with Depth-6 oracle across worker processes."""
    t_start = time.time()
    n = len(positions)
    batch_size = max(5, min(60, n // (workers * 4) + 1))
    tasks = [
        (positions[i:i + batch_size], weights_list, target_depth, time_per_pos)
        for i in range(0, n, batch_size)
    ]

    Xs, scores, depths, outs, orbs, rems = [], [], [], [], [], []
    done = 0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_worker_oracle_batch, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            done += 1
            if res is not None:
                x, sc, dp, ou, ob, rm = res
                Xs.append(x)
                scores.append(sc)
                depths.append(dp)
                outs.append(ou)
                orbs.append(ob)
                rems.append(rm)
            if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                tot_rows = sum(len(a) for a in scores)
                logger.log(f"  Oracle batches: {done}/{len(tasks)} | labeled={tot_rows}")
            if (time.time() - t_start) >= max_sec or logger.remaining_sec() < 60:
                for rem_f in futures:
                    rem_f.cancel()
                break

    if not Xs:
        return None
    return (
        np.vstack(Xs),
        np.concatenate(scores),
        np.concatenate(depths),
        np.concatenate(outs),
        np.concatenate(orbs),
        np.concatenate(rems),
    )


def run_parallel_match(
    pairs_configs, weights_a, book_a, time_a, depth_a,
    spec_b, weights_b, book_b, time_b, depth_b, workers: int
) -> tuple[int, int, int, int, int, float, float]:
    """Run paired seat-swapped games in parallel across workers."""
    n = len(pairs_configs)
    chunk = max(1, (n + workers - 1) // workers)
    tasks = [
        (pairs_configs[i:i + chunk], weights_a, book_a, time_a, depth_a, spec_b, weights_b, book_b, time_b, depth_b)
        for i in range(0, n, chunk)
    ]
    w_tot = d_tot = l_tot = p1_tot = p2_tot = 0
    ta_all = []
    tb_all = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
        for res in ex.map(_worker_match_batch, tasks):
            wa, da, la, p1, p2, ta, tb = res
            w_tot += wa
            d_tot += da
            l_tot += la
            p1_tot += p1
            p2_tot += p2
            ta_all.extend(ta)
            tb_all.extend(tb)
    max_ta = max(ta_all) if ta_all else 0.0
    mean_ta = float(np.mean(ta_all)) if ta_all else 0.0
    return w_tot, d_tot, l_tot, p1_tot, p2_tot, mean_ta, max_ta


# ---------------------------------------------------------------------------
# Main Pipeline Orchestrator
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="18.5-hour Weight & Opening-Book Training Pipeline")
    parser.add_argument("--total_hours", type=float, default=18.5, help="Total wall-clock budget in hours (<20)")
    parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes")
    parser.add_argument("--dry_run", action="store_true", help="Run fast ~1-minute end-to-end validation test")
    parser.add_argument("--resume", action="store_true", help="Resume from saved artifacts in tuning_artifacts/")
    args = parser.parse_args()

    global ARTIFACTS_DIR
    if args.dry_run:
        ARTIFACTS_DIR = os.path.join(ROOT_DIR, "tuning_artifacts_dryrun")

    start_time = time.time()
    logger = PipelineLogger(ARTIFACTS_DIR, start_time, args.total_hours)
    configs_48 = build_48_config_seeds()

    if args.dry_run:
        logger.log("=== STARTING FAST END-TO-END DRY RUN ===")
        s1_games = 24
        s1_max_sec = 45
        s2_target = 60
        s2_max_sec = 45
        s2_depth = 4
        s2_tpos = 0.25
        s3b_games = 12
        s3b_target = 30
        s3b_max_sec = 30
        s3c_iters = 2
        s3c_pairs = 6
        s3c_depth = 3
        s3c_max_sec = 30
        s4_entries = 18
        s4_depth = 4
        s4_tpos = 0.25
        s4_max_sec = 30
        s5_pairs = 2
        s5_workers = 4
        s5_time = 0.30
    else:
        logger.log(f"=== STARTING PRODUCTION 18.5h TRAINING PIPELINE (workers={args.workers}) ===")
        s1_games = 12_000
        s1_max_sec = 2.0 * 3600
        s2_target = 80_000
        s2_max_sec = 5.5 * 3600
        s2_depth = 6
        s2_tpos = 1.4
        s3b_games = 5_000
        s3b_target = 35_000
        s3b_max_sec = 3.5 * 3600
        s3c_iters = 24
        s3c_pairs = 24     # 48 games per +delta/-delta eval
        s3c_depth = 4
        s3c_max_sec = 1.5 * 3600
        s4_entries = 3_500
        s4_depth = 6
        s4_tpos = 2.5
        s4_max_sec = 2.0 * 3600
        s5_pairs = 25      # 50 games per opponent (200 games total across 4 opponents!)
        s5_workers = 4     # Safe memory + zero CPU contention for accurate 1.78s timing!
        s5_time = 1.78

    w0 = np.array(baseline_weights(), dtype=np.float64)

    # ------------------------------------------------------------------
    # STAGE 1: Diverse Self-Play Gen 0
    # ------------------------------------------------------------------
    s1_path = os.path.join(ARTIFACTS_DIR, "stage1_gen0.pkl")
    if args.resume and os.path.exists(s1_path):
        logger.log("STAGE 1: Loading checkpoint stage1_gen0.pkl")
        with open(s1_path, "rb") as f:
            s1_data = pickle.load(f)
        positions_g0 = s1_data["positions"]
        early_counter = s1_data["early_counter"]
    else:
        logger.log(f"STAGE 1: Generating up to {s1_games} diverse self-play games across 48 configs...")
        opp_mix = [("self", 0.50), ("julia10", 0.25), ("bora3", 0.15), ("julia5", 0.10)]
        positions_g0, early_counter, (w, d, l) = run_parallel_selfplay(
            configs_48, s1_games, list(w0), opp_mix,
            fast_limit=0.35 if args.dry_run else 0.45,
            fixed_depth=3 if args.dry_run else 4,
            rand_plies=4, rand_top_k=3,
            workers=args.workers, max_sec=s1_max_sec, seed_base=101, logger=logger,
        )
        with open(s1_path, "wb") as f:
            pickle.dump({"positions": positions_g0, "early_counter": early_counter}, f)
        logger.log(f"STAGE 1 DONE: W/D/L={w}/{d}/{l}, raw_pos={len(positions_g0)}, early_uniq={len(early_counter)}")
        logger.update_progress_md("Stage 1: Gen-0 Self-Play", f"- Positions: {len(positions_g0):,}\n- Early canonical states: {len(early_counter):,}")

    # ------------------------------------------------------------------
    # STAGE 2: Stratified Depth-6 Oracle Distillation
    # ------------------------------------------------------------------
    s2_path = os.path.join(ARTIFACTS_DIR, "oracle_gen0.npz")
    if args.resume and os.path.exists(s2_path):
        logger.log("STAGE 2: Loading checkpoint oracle_gen0.npz")
        z = np.load(s2_path)
        X0, sc0, dp0, ou0, ob0, rm0 = z["X"], z["scores"], z["depths"], z["outcomes"], z["orbits"], z["rems"]
    else:
        sampled = stratified_sample_positions(positions_g0, s2_target, seed=42)
        orb_counts = Counter(p[6] for p in sampled)
        logger.log(f"STAGE 2: Stratified {len(sampled)} positions across orbits {dict(orb_counts)} -> labeling at Depth {s2_depth}...")
        res = run_parallel_oracle(
            sampled, list(w0), target_depth=s2_depth, time_per_pos=s2_tpos,
            workers=args.workers, max_sec=min(s2_max_sec, max(30, logger.remaining_sec() * 0.45)),
            logger=logger,
        )
        X0, sc0, dp0, ou0, ob0, rm0 = res
        np.savez_compressed(s2_path, X=X0, scores=sc0, depths=dp0, outcomes=ou0, orbits=ob0, rems=rm0)
        logger.log(f"STAGE 2 DONE: Labeled {len(X0):,} positions (mean depth={np.mean(dp0):.2f})")
        logger.update_progress_md("Stage 2: Oracle Gen-0", f"- Labeled positions: {len(X0):,}\n- Mean search depth: {np.mean(dp0):.2f}")

    # ------------------------------------------------------------------
    # STAGE 3A: Gen-1 Weight Fitting (Texel + Oracle)
    # ------------------------------------------------------------------
    w1_path = os.path.join(ARTIFACTS_DIR, "weights_gen1.json")
    if args.resume and os.path.exists(w1_path):
        with open(w1_path, "r") as f:
            w1 = np.array(json.load(f)["weights"], dtype=np.float64)
        logger.log("STAGE 3A: Loaded weights_gen1.json")
    else:
        logger.log("STAGE 3A: Fitting weights_gen1 with cross-validated L2 regularization...")
        w1, m1 = fit_weights_texel(X0, sc0, ou0, w0, logger)
        with open(w1_path, "w") as f:
            json.dump({"weights": [float(v) for v in w1], "metrics": m1}, f, indent=2)
        logger.log(f"STAGE 3A DONE: Val BCE {m1['baseline_val_bce']:.6f} -> {m1['best_val_bce']:.6f}")
        logger.update_progress_md("Stage 3A: Fit Gen-1", f"- Val BCE: {m1['baseline_val_bce']:.6f} -> {m1['best_val_bce']:.6f}")

    # ------------------------------------------------------------------
    # STAGE 3B: Iterative Bootstrapping (Gen-1 Self-Play + Gen-2 Refit)
    # ------------------------------------------------------------------
    w2_path = os.path.join(ARTIFACTS_DIR, "weights_gen2.json")
    g1_oracle_path = os.path.join(ARTIFACTS_DIR, "oracle_gen1.npz")
    if args.resume and os.path.exists(w2_path):
        with open(w2_path, "r") as f:
            w2 = np.array(json.load(f)["weights"], dtype=np.float64)
        logger.log("STAGE 3B: Loaded weights_gen2.json")
    else:
        if args.resume and os.path.exists(g1_oracle_path):
            logger.log("STAGE 3B: Loading cached oracle_gen1.npz...")
            z1 = np.load(g1_oracle_path)
            X1, sc1, ou1 = z1["X"], z1["scores"], z1["outcomes"]
            X_all = np.vstack([X0, X1])
            sc_all = np.concatenate([sc0, sc1])
            ou_all = np.concatenate([ou0, ou1])
        else:
            logger.log(f"STAGE 3B: Running Gen-1 self-play bootstrapping ({s3b_games} games)...")
            opp_mix_g1 = [("self", 0.40), ("julia10", 0.30), ("bora3", 0.30)]
            pos_g1, early_g1, (w, d, l) = run_parallel_selfplay(
                configs_48, s3b_games, list(w1), opp_mix_g1,
                fast_limit=0.35 if args.dry_run else 0.45,
                fixed_depth=3 if args.dry_run else 4,
                rand_plies=2, rand_top_k=2,
                workers=args.workers, max_sec=min(s3b_max_sec * 0.45, logger.remaining_sec() * 0.35),
                seed_base=2024, logger=logger,
            )
            early_counter.update(early_g1)
            sampled_g1 = stratified_sample_positions(pos_g1, s3b_target, seed=777)
            logger.log(f"STAGE 3B: Oracle-labeling {len(sampled_g1)} Gen-1 positions...")
            res1 = run_parallel_oracle(
                sampled_g1, list(w1), target_depth=s2_depth, time_per_pos=s2_tpos,
                workers=args.workers, max_sec=min(s3b_max_sec * 0.55, logger.remaining_sec() * 0.35),
                logger=logger,
            )
            if res1 is not None:
                X1, sc1, dp1, ou1, ob1, rm1 = res1
                np.savez_compressed(g1_oracle_path,
                                    X=X1, scores=sc1, depths=dp1, outcomes=ou1, orbits=ob1, rems=rm1)
                X_all = np.vstack([X0, X1])
                sc_all = np.concatenate([sc0, sc1])
                ou_all = np.concatenate([ou0, ou1])
            else:
                X_all, sc_all, ou_all = X0, sc0, ou0

        w2, m2 = fit_weights_texel(X_all, sc_all, ou_all, w0, logger)
        with open(w2_path, "w") as f:
            json.dump({"weights": [float(v) for v in w2], "metrics": m2}, f, indent=2)
        logger.log(f"STAGE 3B DONE: Gen-2 Val BCE={m2['best_val_bce']:.6f} on {len(X_all):,} total positions")
        logger.update_progress_md("Stage 3B: Bootstrapped Gen-2", f"- Total dataset: {len(X_all):,}\n- Val BCE: {m2['best_val_bce']:.6f}")

    # ------------------------------------------------------------------
    # STAGE 3C: Dynamic SPSA Fine-Tuning on Live Paired Matches
    # ------------------------------------------------------------------
    ws_path = os.path.join(ARTIFACTS_DIR, "weights_spsa.json")
    if args.resume and os.path.exists(ws_path):
        with open(ws_path, "r") as f:
            w_spsa = np.array(json.load(f)["weights"], dtype=np.float64)
        logger.log("STAGE 3C: Loaded weights_spsa.json")
    else:
        logger.log(f"STAGE 3C: Running {s3c_iters} SPSA iterations ({s3c_pairs*2} games/iter at depth {s3c_depth})...")
        t_spsa_start = time.time()
        rng = np.random.default_rng(999)
        w_cur = w2.copy()

        # Scale perturbations proportionally to each feature's natural magnitude
        feat_scale = np.maximum(25.0, 0.12 * np.abs(w0))
        # Keep PST & tempo steps gentle
        feat_scale[40:] = 25.0

        for k in range(s3c_iters):
            if (time.time() - t_spsa_start) >= s3c_max_sec or logger.remaining_sec() < 120:
                break
            ak = 0.65 / ((k + 3.0) ** 0.602)
            ck = 1.0 / ((k + 1.0) ** 0.101)
            delta = rng.choice([-1.0, 1.0], size=NUM_FEATURES)
            w_plus = np.clip(w_cur + ck * feat_scale * delta, -30_000.0, 30_000.0)
            w_minus = np.clip(w_cur - ck * feat_scale * delta, -30_000.0, 30_000.0)

            match_cfgs = [configs_48[(k * s3c_pairs + i) % 48] for i in range(s3c_pairs)]
            wp, dp, lp, _, _, _, _ = run_parallel_match(
                match_cfgs, list(w_plus), None, 0.30, s3c_depth,
                "tunable", list(w_minus), None, 0.30, s3c_depth,
                workers=args.workers,
            )
            tot = max(1, wp + dp + lp)
            # Score advantage of w_plus over w_minus in [-1, +1]
            adv = (wp - lp) / tot
            # Update along gradient estimate (keep sign stability)
            if abs(adv) > 0:
                step_dir = (adv / ck) * ak * feat_scale * delta
                w_cur = np.clip(w_cur + np.clip(step_dir, -80.0, 80.0), -30_000.0, 30_000.0)
            logger.log(f"  SPSA iter {k+1}/{s3c_iters}: +delta vs -delta = {wp}W-{dp}D-{lp}L (adv={adv:+.3f})")

        w_spsa = w_cur
        with open(ws_path, "w") as f:
            json.dump({"weights": [float(v) for v in w_spsa]}, f, indent=2)
        logger.log("STAGE 3C DONE.")
        logger.update_progress_md("Stage 3C: SPSA Fine-Tuning", f"- Completed SPSA fine-tuning cleanly.")

    # ------------------------------------------------------------------
    # STAGE 4: Canonical Depth-6/8 Opening Book
    # ------------------------------------------------------------------
    book_path = os.path.join(ARTIFACTS_DIR, "opening_book.pkl")
    if args.resume and os.path.exists(book_path):
        with open(book_path, "rb") as f:
            opening_book = pickle.load(f)
        logger.log(f"STAGE 4: Loaded opening_book.pkl ({len(opening_book)} entries)")
    else:
        logger.log("STAGE 4: Building D4-canonical Depth-6 Opening Book for early-game positions...")
        # Always include ALL 9 canonical ply-0 starts (3 orbits x 3 removed sizes)
        ag_tmp = TunableJuliaAgent()
        seed_targets = {}
        for seed, obs_idx, rem in configs_48:
            b, r, _, _ = new_game(seed)
            code, _, _, _, _, stocks = ag_tmp.encode(b, r, 1)
            cc, _ = canonicalize_state(code, obs_idx)
            orb = OBS_ORBIT[obs_idx]
            seed_targets[(cc, stocks[0], stocks[1], 1)] = orb

        # Add most frequent canonical early-game positions from Stage 1 + Stage 3B
        book_items = [(cc, s0, s1, pl, orb) for (cc, s0, s1, pl), orb in seed_targets.items()]
        seen_keys = set(seed_targets.keys())
        for (cc, s0, s1, pl, _rem, orb), _cnt in early_counter.most_common(s4_entries * 2):
            k = (cc, s0, s1, pl)
            if k not in seen_keys:
                seen_keys.add(k)
                book_items.append((cc, s0, s1, pl, orb))
            if len(book_items) >= s4_entries:
                break

        logger.log(f"  Evaluating {len(book_items)} canonical opening positions at Depth {s4_depth}...")
        batch_sz = max(2, min(20, len(book_items) // (args.workers * 2) + 1))
        b_tasks = [
            (book_items[i:i + batch_sz], list(w2), s4_depth, s4_tpos)
            for i in range(0, len(book_items), batch_sz)
        ]
        opening_book = {}
        t_b0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_book_batch, bt) for bt in b_tasks]
            for fut in as_completed(futs):
                for key, mv, depth_done in fut.result():
                    opening_book[key] = mv
                if (time.time() - t_b0) >= s4_max_sec or logger.remaining_sec() < 60:
                    for rf in futs:
                        rf.cancel()
                    break

        with open(book_path, "wb") as f:
            pickle.dump(opening_book, f, protocol=4)
        comp_bytes = len(zlib.compress(pickle.dumps(opening_book, protocol=4), level=9))
        logger.log(f"STAGE 4 DONE: Built {len(opening_book)} opening book entries ({comp_bytes/1024:.1f} KB compressed)")
        logger.update_progress_md("Stage 4: Opening Book", f"- Canonical entries: {len(opening_book)}\n- Compressed size: {comp_bytes/1024:.1f} KB")

    # ------------------------------------------------------------------
    # STAGE 5: Full-Time Validation Tournament & Candidate Selection
    # ------------------------------------------------------------------
    # Release large training arrays from parent process before launching Stage 5 workers
    s1_data = positions_g0 = early_counter = pos_g1 = sampled_g1 = None
    X0 = sc0 = ou0 = dp0 = ob0 = rm0 = X1 = sc1 = ou1 = X_all = sc_all = ou_all = z = z1 = None
    gc.collect()
    logger.log(f"STAGE 5A: Candidate selection (knockout screening at budget={s5_time:.2f}s, workers={s5_workers})...")
    screen_pairs = 2 if args.dry_run else min(15, s5_pairs)
    val_cfgs_screen = [configs_48[(i * 7) % 48] for i in range(screen_pairs)]
    screen_opponents = ["greedy_agent", "random_agent"] if args.dry_run else ["student_agent_julia10", "student_agent_bora3"]

    candidates = [
        ("gen2_book", w2, opening_book),
        ("spsa_book", w_spsa, opening_book),
        ("baseline_book", w0, opening_book),
    ]

    best_cand_name = "gen2_book"
    best_cand_score = -1.0
    best_cand_weights = w2
    best_cand_book = opening_book
    tournament_report = {"stage5a_screening": {}, "stage5b_final": {}}

    for cname, cw, cbook in candidates:
        if logger.remaining_sec() < 180 and best_cand_score >= 0:
            break
        tot_w = tot_d = tot_l = 0
        opp_details = {}
        for opp_name in screen_opponents:
            if logger.remaining_sec() < 120 and best_cand_score >= 0:
                break
            wa, da, la, p1w, p2w, mean_t, max_t = run_parallel_match(
                val_cfgs_screen, list(cw), cbook, 0.30 if args.dry_run else s5_time, 3 if args.dry_run else None,
                opp_name, None, None, 1.80, None, workers=s5_workers,
            )
            sc_pct = 100.0 * (wa + 0.5 * da) / max(1, wa + da + la)
            tot_w += wa
            tot_d += da
            tot_l += la
            opp_details[opp_name] = {
                "W": wa, "D": da, "L": la, "pct": sc_pct,
                "p1_w": p1w, "p2_w": p2w, "mean_t": mean_t, "max_t": max_t
            }
            logger.log(f"  [5A {cname}] vs {opp_name}: {wa}W-{da}D-{la}L ({sc_pct:.1f}%) | t_mean={mean_t:.2f}s t_max={max_t:.2f}s")

        overall_pct = 100.0 * (tot_w + 0.5 * tot_d) / max(1, tot_w + tot_d + tot_l)
        tournament_report["stage5a_screening"][cname] = {"W": tot_w, "D": tot_d, "L": tot_l, "pct": overall_pct, "details": opp_details}
        logger.log(f"  ==> SCREENING {cname}: {tot_w}W-{tot_d}D-{tot_l}L ({overall_pct:.1f}%)")
        if overall_pct > best_cand_score:
            best_cand_score = overall_pct
            best_cand_name = cname
            best_cand_weights = cw
            best_cand_book = cbook or {}

    # Stage 5B: Deep full-time confirmation tournament for the champion across top 4 agents
    final_opponents = ["greedy_agent", "random_agent"] if args.dry_run else [
        "student_agent_julia10", "student_agent_julia9", "student_agent_julia5", "student_agent_bora3"
    ]
    final_pairs = 2 if args.dry_run else s5_pairs
    val_cfgs_final = [configs_48[(i * 11 + 3) % 48] for i in range(final_pairs)]
    logger.log(f"STAGE 5B: Full validation of champion '{best_cand_name}' ({final_pairs*2} games/opp)...")
    ft_w = ft_d = ft_l = 0
    for opp_name in final_opponents:
        if logger.remaining_sec() < 120:
            break
        wa, da, la, p1w, p2w, mean_t, max_t = run_parallel_match(
            val_cfgs_final, list(best_cand_weights), best_cand_book,
            0.30 if args.dry_run else s5_time, 3 if args.dry_run else None,
            opp_name, None, None, 1.80, None, workers=s5_workers,
        )
        sc_pct = 100.0 * (wa + 0.5 * da) / max(1, wa + da + la)
        ft_w += wa
        ft_d += da
        ft_l += la
        tournament_report["stage5b_final"][opp_name] = {
            "W": wa, "D": da, "L": la, "pct": sc_pct,
            "p1_w": p1w, "p2_w": p2w, "mean_t": mean_t, "max_t": max_t
        }
        logger.log(f"  [5B {best_cand_name}] vs {opp_name}: {wa}W-{da}D-{la}L ({sc_pct:.1f}%) | P1={p1w}/{final_pairs} P2={p2w}/{final_pairs} | t_mean={mean_t:.2f}s t_max={max_t:.2f}s")
    ft_pct = 100.0 * (ft_w + 0.5 * ft_d) / max(1, ft_w + ft_d + ft_l)
    logger.log(f"  ==> FINAL CHAMPION '{best_cand_name}' SCORE: {ft_w}W-{ft_d}D-{ft_l}L ({ft_pct:.1f}%)")
    if (ft_w + ft_d + ft_l) > 0:
        best_cand_score = ft_pct

    with open(os.path.join(ARTIFACTS_DIR, "final_tournament.json"), "w") as f:
        json.dump(tournament_report, f, indent=2)

    # Export champion as agents/student_agent_julia11.py (or dryrun file during --dry_run)
    out_agent_path = (
        os.path.join(ARTIFACTS_DIR, "student_agent_julia11_dryrun.py")
        if args.dry_run
        else os.path.join(ROOT_DIR, "agents", "student_agent_julia11.py")
    )
    fsize = export_student_agent(
        out_agent_path,
        "student_agent_julia11",
        "StudentAgentJulia11",
        best_cand_weights,
        best_cand_book,
        time_budget=s5_time if not args.dry_run else 1.78,
        metadata={"summary": f"winner={best_cand_name}, score={best_cand_score:.1f}%"},
    )
    logger.log(f"EXPORTED {out_agent_path} ({fsize/1024:.1f} KB, candidate={best_cand_name})")

    # Also validate a submission-compliant "student_agent" copy cleanly
    sub_test_path = os.path.join(ARTIFACTS_DIR, "student_agent.py")
    export_student_agent(
        sub_test_path,
        "student_agent",
        "StudentAgentJulia11",
        best_cand_weights,
        best_cand_book,
        time_budget=s5_time if not args.dry_run else 1.78,
        metadata={"summary": f"winner={best_cand_name}, score={best_cand_score:.1f}%"},
    )
    val_cmd = [sys.executable, os.path.join(ROOT_DIR, "validate_submission.py"), sub_test_path, "--games", "2", "--in_process"]
    val_res = subprocess.run(val_cmd, capture_output=True, text=True)
    logger.log("VALIDATION OUTPUT:\n" + val_res.stdout)
    if val_res.returncode != 0:
        logger.log("VALIDATION STDERR:\n" + val_res.stderr)

    logger.update_progress_md(
        "Stage 5: Final Champion",
        f"- Best candidate: `{best_cand_name}` ({best_cand_score:.1f}%)\n"
        f"- Exported: `agents/student_agent_julia11.py` ({fsize/1024:.1f} KB)\n"
        f"- Validator exit code: `{val_res.returncode}`",
    )
    logger.log("=== PIPELINE COMPLETE ===")


if __name__ == "__main__":
    main()
