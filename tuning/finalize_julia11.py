"""Final Refinement, Clean w0-Opening Book, & Validation Tournament for student_agent_julia11.

Uses the 113,698 Depth-6 oracle positions and 1,072 canonical openings already generated to:
  1. Fit locked-global + obstacle/phase PST weights (w_pst_clean) without disturbing tactical ratios
  2. Build a clean D4-canonical Depth-6 Opening Book using w0 (with even_depth_commit=False)
  3. Screen w0_normal_nobook vs w0_normal_bookW0 vs pst_normal_bookW0 against julia9 & bora3 (48 games each)
  4. Validate the winning champion across julia10, julia9, julia5, bora3 and export student_agent_julia11.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import json
import math
import os
import pickle
import subprocess
import sys
import time
import zlib

import numpy as np
from scipy.optimize import minimize

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import constants
import agents
from helpers import new_game, execute_move, check_endgame
from store import AGENT_REGISTRY
from tuning.symmetry import OBS_ORBIT, ORBIT_NAMES, SYM_CELL_INFO, canonicalize_state
from tuning.features import BITS, TunableJuliaAgent, baseline_weights
from tuning.pipeline import build_48_config_seeds, export_student_agent, ARTIFACTS_DIR


def _worker_book_w0(args):
    items, weights_list, target_depth, time_per_pos = args
    constants.configure_rules(allow_moves=True, win_length=4)
    constants.STEP_TIME_LIMIT = max(10.0, time_per_pos + 1.0)
    ag = TunableJuliaAgent(
        weights=weights_list,
        time_budget=time_per_pos,
        fixed_depth=target_depth,
        even_depth_commit=False,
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
        best_d = 0
        for d in range(1, target_depth + 1):
            try:
                sc, mv = ag.search(canon_code, mine, theirs, sizes, stock, other_stock, player, 0, d, -math.inf, math.inf)
                if mv is not None:
                    best_mv = mv
                    best_d = d
                    if abs(sc) >= 9_990_000:
                        break
            except Exception:
                break

        if best_mv is not None and best_d >= 4:
            results.append(((canon_code, stock, other_stock, player), best_mv, best_d))
    return results


def _worker_eval_match(args):
    pairs_list, weights_a, book_a, time_a, opp_spec = args
    constants.configure_rules(allow_moves=True, win_length=4)
    w = d = l = p1w = p2w = 0
    ta = []
    for seed, _, _ in pairs_list:
        for swap in (False, True):
            board, reserves, _, _ = new_game(seed)
            ag_a = TunableJuliaAgent(
                weights=weights_a,
                opening_book=book_a,
                time_budget=time_a,
                fixed_depth=None,
                even_depth_commit=False,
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


def run_match(pairs_cfgs, weights_a, book_a, time_a, opp_spec, workers=4):
    chunk = max(1, (len(pairs_cfgs) + workers - 1) // workers)
    tasks = [
        (pairs_cfgs[i:i + chunk], weights_a, book_a, time_a, opp_spec)
        for i in range(0, len(pairs_cfgs), chunk)
    ]
    wt = dt = lt = p1t = p2t = 0
    tall = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for w, d, l, p1w, p2w, ta in ex.map(_worker_eval_match, tasks):
            wt += w; dt += d; lt += l; p1t += p1w; p2t += p2w
            tall.extend(ta)
    pct = 100.0 * (wt + 0.5 * dt) / max(1, wt + dt + lt)
    return wt, dt, lt, p1t, p2t, float(np.mean(tall)), max(tall)


def fit_pst_only(logger_fn):
    z0 = np.load(os.path.join(ARTIFACTS_DIR, "oracle_gen0.npz"))
    z1 = np.load(os.path.join(ARTIFACTS_DIR, "oracle_gen1.npz"))
    X = np.vstack([z0["X"], z1["X"]]).astype(np.float64)
    sc = np.concatenate([z0["scores"], z1["scores"]]).astype(np.float64)
    ou = np.concatenate([z0["outcomes"], z1["outcomes"]]).astype(np.float64)
    w0 = np.array(baseline_weights(), dtype=np.float64)

    K_SCALE = 3200.0
    p_oracle = 1.0 / (1.0 + np.exp(-np.clip(sc / K_SCALE, -20.0, 20.0)))
    y = 0.80 * p_oracle + 0.20 * ou

    K_EFF = 6000.0
    X_glob = (X[:, :40] @ w0[:40]) / K_EFF
    X_free = X[:, 40:]

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(y))
    n_val = int(0.15 * len(y))
    vi, ti = perm[:n_val], perm[n_val:]

    best_reg = 1e-2
    best_vl = float("inf")
    for reg_pst in (5e-3, 1e-2, 2.5e-2):
        bounds = [(-160.0 / K_EFF, 160.0 / K_EFF), (-160.0 / K_EFF, 160.0 / K_EFF)] + [(-200.0 / K_EFF, 200.0 / K_EFF)] * 198

        def lg(th):
            z = np.clip(X_glob[ti] + X_free[ti] @ th, -25.0, 25.0)
            p = 1.0 / (1.0 + np.exp(-z))
            bce = -np.mean(y[ti] * np.log(p + 1e-12) + (1.0 - y[ti]) * np.log(1.0 - p + 1e-12))
            reg = 0.5 * reg_pst * float(np.sum(th[2:] ** 2)) + 0.5 * 5e-4 * float(np.sum(th[:2] ** 2))
            err = (p - y[ti]) / len(ti)
            g = X_free[ti].T @ err
            g[2:] += reg_pst * th[2:]
            g[:2] += 5e-4 * th[:2]
            return bce + reg, g

        res = minimize(lg, np.zeros(200), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 250})
        z_v = np.clip(X_glob[vi] + X_free[vi] @ res.x, -25.0, 25.0)
        p_v = 1.0 / (1.0 + np.exp(-z_v))
        vl = float(-np.mean(y[vi] * np.log(p_v + 1e-12) + (1.0 - y[vi]) * np.log(1.0 - p_v + 1e-12)))
        wf = res.x * K_EFF
        logger_fn(f"  PST CV reg={reg_pst:.1e} -> val_bce={vl:.6f} | tempo=({wf[0]:+.1f},{wf[1]:+.1f}) | PST std={wf[2:].std():.1f} [{wf[2:].min():+.1f}, {wf[2:].max():+.1f}]")
        if vl < best_vl:
            best_vl = vl
            best_reg = reg_pst

    # Refit on 100% of data
    bounds = [(-160.0 / K_EFF, 160.0 / K_EFF), (-160.0 / K_EFF, 160.0 / K_EFF)] + [(-200.0 / K_EFF, 200.0 / K_EFF)] * 198

    def lg_all(th):
        z = np.clip(X_glob + X_free @ th, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        bce = -np.mean(y * np.log(p + 1e-12) + (1.0 - y) * np.log(1.0 - p + 1e-12))
        reg = 0.5 * best_reg * float(np.sum(th[2:] ** 2)) + 0.5 * 5e-4 * float(np.sum(th[:2] ** 2))
        err = (p - y) / len(y)
        g = X_free.T @ err
        g[2:] += best_reg * th[2:]
        g[:2] += 5e-4 * th[:2]
        return bce + reg, g

    res = minimize(lg_all, np.zeros(200), method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 300})
    w_pst = w0.copy()
    w_pst[40:] = res.x * K_EFF
    with open(os.path.join(ARTIFACTS_DIR, "weights_pst_clean.json"), "w") as f:
        json.dump({"weights": [float(v) for v in w_pst], "reg_pst": best_reg}, f, indent=2)
    return w_pst


def build_w0_book(w0, logger_fn, workers=12):
    book_path = os.path.join(ARTIFACTS_DIR, "opening_book_w0.pkl")
    if os.path.exists(book_path):
        with open(book_path, "rb") as f:
            bk = pickle.load(f)
        logger_fn(f"Loaded cached opening_book_w0.pkl ({len(bk)} entries)")
        return bk

    with open(os.path.join(ARTIFACTS_DIR, "stage1_gen0.pkl"), "rb") as f:
        early_counter = pickle.load(f)["early_counter"]
    configs_48 = build_48_config_seeds()
    ag_tmp = TunableJuliaAgent()
    seed_targets = {}
    for seed, obs_idx, rem in configs_48:
        b, r, _, _ = new_game(seed)
        code, _, _, _, _, stocks = ag_tmp.encode(b, r, 1)
        cc, _ = canonicalize_state(code, obs_idx)
        seed_targets[(cc, stocks[0], stocks[1], 1)] = OBS_ORBIT[obs_idx]

    book_items = [(cc, s0, s1, pl, orb) for (cc, s0, s1, pl), orb in seed_targets.items()]
    seen_keys = set(seed_targets.keys())
    for (cc, s0, s1, pl, _rem, orb), _cnt in early_counter.most_common(4000):
        k = (cc, s0, s1, pl)
        if k not in seen_keys:
            seen_keys.add(k)
            book_items.append((cc, s0, s1, pl, orb))

    logger_fn(f"Building clean w0 Depth-6 Opening Book ({len(book_items)} states)...")
    batch_sz = max(4, len(book_items) // (workers * 3) + 1)
    tasks = [(book_items[i:i + batch_sz], list(w0), 6, 2.5) for i in range(0, len(book_items), batch_sz)]
    bk = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_worker_book_w0, tasks):
            for k, mv, _d in res:
                bk[k] = mv
    with open(book_path, "wb") as f:
        pickle.dump(bk, f, protocol=4)
    comp_kb = len(zlib.compress(pickle.dumps(bk, protocol=4), level=9)) / 1024.0
    logger_fn(f"Opening book w0 complete: {len(bk)} entries ({comp_kb:.1f} KB compressed)")
    return bk


def main():
    t0 = time.time()
    deadline = t0 + 3.6 * 3600.0
    log_file = os.path.join(ARTIFACTS_DIR, "finalize.log")

    def log(msg):
        el = time.time() - t0
        m, s = divmod(int(el), 60)
        h, m = divmod(m, 60)
        line = f"[{h:02d}h:{m:02d}m:{s:02d}s] {msg}"
        print(line, flush=True)
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log("=== FINALIZE JULIA11: LOCKED-GLOBAL PST + CLEAN W0 OPENING BOOK ===")
    w0 = np.array(baseline_weights(), dtype=np.float64)
    w_pst = fit_pst_only(log)
    book_w0 = build_w0_book(w0, log, workers=12)
    gc.collect()

    configs_48 = build_48_config_seeds()
    # 12 pairs = 24 games covering all 3 obstacle orbits evenly
    screen_cfgs = [configs_48[(i * 4) % 48] for i in range(12)]
    candidates = [
        ("w0_normal_nobook", w0, None),
        ("w0_normal_bookW0", w0, book_w0),
        ("pst_normal_bookW0", w_pst, book_w0),
    ]

    best_name, best_pct, best_w, best_bk = "w0_normal_nobook", -1.0, w0, None
    results = {"screening": {}, "final": {}}

    for cname, cw, cbk in candidates:
        if time.time() > deadline - 300 and best_pct >= 0:
            break
        tw = td = tl = 0
        det = {}
        for opp in ("student_agent_julia9", "student_agent_bora3"):
            wa, da, la, p1w, p2w, mt, mxt = run_match(screen_cfgs, list(cw), cbk, 1.78, opp, workers=4)
            pct = 100.0 * (wa + 0.5 * da) / max(1, wa + da + la)
            tw += wa; td += da; tl += la
            det[opp] = {"W": wa, "D": da, "L": la, "pct": pct, "p1_w": p1w, "p2_w": p2w, "mean_t": mt, "max_t": mxt}
            log(f"  [Screen {cname}] vs {opp}: {wa}W-{da}D-{la}L ({pct:.1f}%) | P1={p1w}/12 P2={p2w}/12 | mean={mt:.2f}s max={mxt:.2f}s")
        opct = 100.0 * (tw + 0.5 * td) / max(1, tw + td + tl)
        results["screening"][cname] = {"W": tw, "D": td, "L": tl, "pct": opct, "details": det}
        log(f"  ==> {cname} SCREENING TOTAL: {tw}W-{td}D-{tl}L ({opct:.1f}%)")
        if opct > best_pct:
            best_pct = opct
            best_name = cname
            best_w = cw
            best_bk = cbk

    # Final confirmation across top 4 opponents (20 pairs = 40 games each, or as time allows)
    final_cfgs = [configs_48[(i * 7 + 1) % 48] for i in range(18)]  # 36 games per opp across all 3 orbits
    log(f"=== FINAL CONFIRMATION FOR '{best_name}' (36 games/opp) ===")
    fw = fd = fl = 0
    for opp in ("student_agent_julia10", "student_agent_julia9", "student_agent_julia5", "student_agent_bora3"):
        if time.time() > deadline - 120:
            break
        wa, da, la, p1w, p2w, mt, mxt = run_match(final_cfgs, list(best_w), best_bk, 1.78, opp, workers=4)
        pct = 100.0 * (wa + 0.5 * da) / max(1, wa + da + la)
        fw += wa; fd += da; fl += la
        results["final"][opp] = {"W": wa, "D": da, "L": la, "pct": pct, "p1_w": p1w, "p2_w": p2w, "mean_t": mt, "max_t": mxt}
        log(f"  [Final {best_name}] vs {opp}: {wa}W-{da}D-{la}L ({pct:.1f}%) | P1={p1w}/18 P2={p2w}/18 | mean={mt:.2f}s max={mxt:.2f}s")

    fpct = 100.0 * (fw + 0.5 * fd) / max(1, fw + fd + fl)
    log(f"==> FINAL CHAMPION '{best_name}': {fw}W-{fd}D-{fl}L ({fpct:.1f}%)")

    with open(os.path.join(ARTIFACTS_DIR, "finalize_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    out_path = os.path.join(ROOT_DIR, "agents", "student_agent_julia11.py")
    fsize = export_student_agent(
        out_path,
        "student_agent_julia11",
        "StudentAgentJulia11",
        best_w,
        best_bk or {},
        time_budget=1.78,
        metadata={"summary": f"champion={best_name}, score={fpct:.1f}%"},
        even_depth_commit=False,
    )
    log(f"EXPORTED {out_path} ({fsize/1024:.1f} KB, even_depth_commit=False)")

    sub_path = os.path.join(ARTIFACTS_DIR, "student_agent.py")
    export_student_agent(
        sub_path,
        "student_agent",
        "StudentAgentJulia11",
        best_w,
        best_bk or {},
        time_budget=1.78,
        metadata={"summary": f"champion={best_name}, score={fpct:.1f}%"},
        even_depth_commit=False,
    )
    vr = subprocess.run([sys.executable, os.path.join(ROOT_DIR, "validate_submission.py"), sub_path, "--games", "2", "--in_process"],
                        capture_output=True, text=True)
    log("VALIDATION:\n" + vr.stdout)


if __name__ == "__main__":
    main()
