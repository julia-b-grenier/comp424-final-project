"""Run exhaustive 96-game (48 configs x 2 seats) head-to-head match: julia13 vs julia12."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from tuning.championship import _worker_pair_batch, summarize_pairing
from tuning.pipeline import ARTIFACTS_DIR, build_48_config_seeds


def main():
    parser = argparse.ArgumentParser(description="96-game match: student_agent_julia13 vs student_agent_julia12")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker processes (default 4)")
    parser.add_argument("--resume", action="store_true", help="Resume from saved j13_vs_j12_results.json")
    args = parser.parse_args()

    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    ckpt_path = os.path.join(ARTIFACTS_DIR, "j13_vs_j12_results.json")
    log_path = os.path.join(ARTIFACTS_DIR, "j13_vs_j12.log")
    t_start = time.time()

    def log(msg: str) -> None:
        el = time.time() - t_start
        m, s = divmod(int(el), 60)
        h, m = divmod(m, 60)
        line = f"[{h:02d}h:{m:02d}m:{s:02d}s] {msg}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    ag_a, ag_b = "student_agent_julia13", "student_agent_julia12"
    done_list: list[dict] = []
    if args.resume and os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            done_list = json.load(f).get("games", [])
        log(f"Loaded checkpoint: {len(done_list)}/96 games complete.")

    configs_48 = build_48_config_seeds()
    done_seeds = {g["seed"] for g in done_list if g["seat_a"] == 1} & {g["seed"] for g in done_list if g["seat_a"] == 2}
    remaining_cfgs = [c for c in configs_48 if c[0] not in done_seeds]

    log(f"=== MATCH: {ag_a} vs {ag_b} ({len(remaining_cfgs)*2} games remaining, workers={args.workers}) ===")
    if remaining_cfgs:
        batch_sz = 3  # 6 games per worker batch
        tasks = [(remaining_cfgs[i:i + batch_sz], ag_a, ag_b) for i in range(0, len(remaining_cfgs), batch_sz)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_pair_batch, t) for t in tasks]
            completed = 0
            for fut in as_completed(futs):
                done_list.extend(fut.result())
                completed += 1
                st = summarize_pairing(ag_a, ag_b, done_list)
                if completed % 2 == 0 or completed == len(tasks):
                    log(
                        f"  [{len(done_list):2d}/96g] {st['W']}W-{st['D']}D-{st['L']}L ({st['pct_a']:.1f}%) | "
                        f"P1:+{st['p1_w']}/-{st['p1_l']} P2:+{st['p2_w']}/-{st['p2_l']} | "
                        f"MeanT=({st['mean_a']:.3f}s,{st['mean_b']:.3f}s) MaxT=({st['max_a']:.2f}s,{st['max_b']:.2f}s)"
                    )
                    with open(ckpt_path, "w", encoding="utf-8") as f:
                        json.dump({"games": done_list, "summary": st}, f, indent=2)

    st = summarize_pairing(ag_a, ag_b, done_list)
    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump({"games": done_list, "summary": st}, f, indent=2)
    log(
        f"=== FINAL {ag_a} vs {ag_b} (96g): {st['W']}W-{st['D']}D-{st['L']}L ({st['pct_a']:.1f}%) | "
        f"P1:+{st['p1_w']}/-{st['p1_l']} P2:+{st['p2_w']}/-{st['p2_l']} | "
        f"Orbits C:{st['orbits']['corner']['pct']:.1f}% E:{st['orbits']['edge']['pct']:.1f}% Ctr:{st['orbits']['center']['pct']:.1f}% | "
        f"SoftTO=({st['soft_a']},{st['soft_b']}) Ill=({st['ill_a']},{st['ill_b']}) ==="
    )


if __name__ == "__main__":
    main()
