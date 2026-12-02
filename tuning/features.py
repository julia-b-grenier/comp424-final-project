"""Tapered obstacle-aware feature extraction, baseline weights, and TunableJuliaAgent.

Feature Vector Layout (240 features total, WIN_LENGTH=4):
  0..19   : Early-phase global features (scaled by rem_res / 16)
  20..39  : Late-phase global features  (scaled by (16 - rem_res) / 16)
  40..41  : Tempo (side-to-move bonus): [40]=early, [41]=late
  42..239 : Canonical obstacle-specific, symmetry-folded, tapered Piece-Square Table (198 weights)
            idx = 42 + phase * 99 + size * 33 + sym_cell_id (phase: 0=early, 1=late)
"""
from __future__ import annotations

from math import inf
from time import perf_counter
import numpy as np

import constants
from agents.agent import Agent
from helpers import LINES, Move
from tuning.symmetry import (
    NUM_SYM_CELLS,
    RAW_TO_SYM,
    canonicalize_state,
    inverse_transform_move,
)

MATE_SCORE = 10_000_000
TABLE_LIMIT = 262_144
EVAL_CACHE_LIMIT = 262_144
EXACT, LOWER, UPPER = 0, 1, 2
NUM_FEATURES = 240

# Map (held_count, blocker_count) -> global feature offset 6..14
HB_INDEX = {
    (1, 0): 6, (1, 1): 7, (1, 2): 8, (1, 3): 9,
    (2, 0): 10, (2, 1): 11, (2, 2): 12,
    (3, 0): 13, (3, 1): 14,
}

# Static board geometry shared across helper functions
CELLS = tuple((r, c) for r in range(4) for c in range(4))
BITS = tuple(1 << i for i in range(16))
FULL = (1 << 16) - 1
CENTRALITY = tuple(min(r, 3 - r) + min(c, 3 - c) for r, c in CELLS)
INDEXES = {cell: i for i, cell in enumerate(CELLS)}
LINES_BITMASKS = {
    length: tuple(sum(BITS[INDEXES[cell]] for cell in line) for line in lines)
    for length, lines in LINES.items()
}

# 64-entry stack decoder: (top_owner, top_size, below_stack)
TOP_TABLE = []
# 64-entry buried counter: (p1_buried_below_top, p2_buried_below_top)
BURIED_TABLE = []
for _stack in range(64):
    _high = (_stack >> 4) & 3
    _mid = (_stack >> 2) & 3
    _low = _stack & 3
    if _high:
        _owner, _size, _below = _high, 2, (_stack & 15)
        _bp1 = (1 if _mid == 1 else 0) + (1 if _low == 1 else 0)
        _bp2 = (1 if _mid == 2 else 0) + (1 if _low == 2 else 0)
    elif _mid:
        _owner, _size, _below = _mid, 1, (_stack & 3)
        _bp1 = 1 if _low == 1 else 0
        _bp2 = 1 if _low == 2 else 0
    elif _low:
        _owner, _size, _below = _low, 0, 0
        _bp1, _bp2 = 0, 0
    else:
        _owner, _size, _below = 0, 0, 0
        _bp1, _bp2 = 0, 0
    TOP_TABLE.append((_owner, _size, _below))
    BURIED_TABLE.append((_bp1, _bp2))
TOP_TABLE = tuple(TOP_TABLE)
BURIED_TABLE = tuple(BURIED_TABLE)

# Precompute win & near tables once
WINS_TABLES = {}
NEAR_TABLES = {}
for _length, _lines in LINES_BITMASKS.items():
    _wins = bytearray(FULL + 1)
    _near = [[] for _ in _wins]
    for _line in _lines:
        _extras = FULL ^ _line
        _rest = _extras
        while True:
            _wins[_line | _rest] = 1
            _gaps = _line
            while _gaps:
                _gap = _gaps & -_gaps
                _gaps ^= _gap
                _near[(_line ^ _gap) | _rest].append((_line, _gap))
            if not _rest:
                break
            _rest = (_rest - 1) & _extras
    WINS_TABLES[_length] = _wins
    NEAR_TABLES[_length] = _near


def baseline_weights() -> list[float]:
    """Return initial weight vector matching julia10's proven constants."""
    w = [0.0] * NUM_FEATURES
    # Material (reserve S/M/L, board S/M/L) - early (0..5) and late (20..25)
    for base in (0, 20):
        w[base + 0] = 100.0
        w[base + 1] = 220.0
        w[base + 2] = 480.0
        w[base + 3] = 140.0
        w[base + 4] = 320.0
        w[base + 5] = 600.0

        # Line progress x blocker decay (LINE_WEIGHTS[4] * BLOCKER_FACTOR)
        w[base + 6] = 500.0   # (1,0)
        w[base + 7] = 192.0   # (1,1)
        w[base + 8] = 74.0    # (1,2)
        w[base + 9] = 28.0    # (1,3)
        w[base + 10] = 2000.0 # (2,0)
        w[base + 11] = 770.0  # (2,1)
        w[base + 12] = 296.0  # (2,2)
        w[base + 13] = 6800.0 # (3,0)
        w[base + 14] = 2618.0 # (3,1)

        w[base + 15] = 350.0   # large_on_feasible_line
        w[base + 16] = 2400.0  # trapped_reveal_threat
        w[base + 17] = 4200.0  # single_threat
        w[base + 18] = 12000.0 # fork_threat
        w[base + 19] = 0.0     # trapped_enemy_diff
    return w


def build_pst_luts(weights_int: list[int], obs_idx: int):
    """Build 6 fast 256-entry half-board LUTs for the given obstacle index (0..15).

    Returns (early_lo[3][256], early_hi[3][256], late_lo[3][256], late_hi[3][256]).
    """
    raw_to_sym = RAW_TO_SYM[obs_idx]
    early_lo = []
    early_hi = []
    late_lo = []
    late_hi = []

    for size in range(3):
        e_cells = [0 if raw_to_sym[i] < 0 else weights_int[42 + size * 33 + raw_to_sym[i]] for i in range(16)]
        l_cells = [0 if raw_to_sym[i] < 0 else weights_int[42 + 99 + size * 33 + raw_to_sym[i]] for i in range(16)]

        elo = [0] * 256
        ehi = [0] * 256
        llo = [0] * 256
        lhi = [0] * 256
        for byte in range(256):
            se_lo = se_hi = sl_lo = sl_hi = 0
            for b in range(8):
                if (byte >> b) & 1:
                    se_lo += e_cells[b]
                    sl_lo += l_cells[b]
                    se_hi += e_cells[b + 8]
                    sl_hi += l_cells[b + 8]
            elo[byte] = se_lo
            ehi[byte] = se_hi
            llo[byte] = sl_lo
            lhi[byte] = sl_hi

        early_lo.append(tuple(elo))
        early_hi.append(tuple(ehi))
        late_lo.append(tuple(llo))
        late_hi.append(tuple(lhi))

    return tuple(early_lo), tuple(early_hi), tuple(late_lo), tuple(late_hi)


def extract_features(code: int, obstacle: int, stock_p1: int, stock_p2: int,
                     player_to_move: int, allow_moves: bool = True) -> np.ndarray:
    """Extract exact 240-dim tapered feature vector phi(s) from the perspective of player_to_move."""
    obs_idx = obstacle.bit_length() - 1
    raw_to_sym = RAW_TO_SYM[obs_idx]
    active_lines = tuple(line for line in LINES_BITMASKS[4] if not (line & obstacle))

    p1_mask = p2_mask = 0
    s0 = s1 = s2 = 0
    buried_p1_under_p1 = buried_p2_under_p1 = 0
    buried_p1_under_p2 = buried_p2_under_p2 = 0

    for i in range(16):
        bit = BITS[i]
        if bit & obstacle:
            continue
        stack = (code >> (6 * i)) & 63
        if not stack:
            continue
        owner, size, _ = TOP_TABLE[stack]
        if owner:
            if size == 0:
                s0 |= bit
            elif size == 1:
                s1 |= bit
            else:
                s2 |= bit
            if owner == 1:
                p1_mask |= bit
                bp1, bp2 = BURIED_TABLE[stack]
                buried_p1_under_p1 += bp1
                buried_p2_under_p1 += bp2
            else:
                p2_mask |= bit
                bp1, bp2 = BURIED_TABLE[stack]
                buried_p1_under_p2 += bp1
                buried_p2_under_p2 += bp2

    mine, theirs = (p1_mask, p2_mask) if player_to_move == 1 else (p2_mask, p1_mask)
    stock, other_stock = (stock_p1, stock_p2) if player_to_move == 1 else (stock_p2, stock_p1)
    buried_diff = (
        (buried_p2_under_p1 - buried_p1_under_p2)
        if player_to_move == 1
        else (buried_p1_under_p2 - buried_p2_under_p1)
    )

    rem_res = (
        (stock & 3) + ((stock >> 2) & 3) + (stock >> 4)
        + (other_stock & 3) + ((other_stock >> 2) & 3) + (other_stock >> 4)
    )
    if rem_res > 16:
        rem_res = 16
    elif rem_res < 0:
        rem_res = 0
    e_frac = rem_res / 16.0
    l_frac = (16 - rem_res) / 16.0

    # Raw symmetric (mine - theirs) vector for the 20 base features + 99 PST entries
    base = [0.0] * 20
    pst = [0.0] * 99

    sizes = (s0, s1, s2)
    base[19] = float(buried_diff)

    for owned, opposing, reserve, side, sign in (
        (mine, theirs, stock, player_to_move, 1.0),
        (theirs, mine, other_stock, 3 - player_to_move, -1.0),
    ):
        res_small = reserve & 3
        res_med = (reserve >> 2) & 3
        res_large = reserve >> 4

        base[0] += sign * res_small
        base[1] += sign * res_med
        base[2] += sign * res_large
        base[3] += sign * (owned & s0).bit_count()
        base[4] += sign * (owned & s1).bit_count()
        base[5] += sign * (owned & s2).bit_count()

        # PST contributions per size
        for sz in range(3):
            m = owned & sizes[sz]
            off = sz * 33
            while m:
                b = m & -m
                m ^= b
                sym_id = raw_to_sym[b.bit_length() - 1]
                if sym_id >= 0:
                    pst[off + sym_id] += sign

        threats = 0
        avail_large = res_large + ((owned & s2).bit_count() if allow_moves else 0)
        avail_med = res_med + ((owned & s1).bit_count() if allow_moves else 0)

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

            hc = held.bit_count()
            bc = blockers.bit_count()
            hb_idx = HB_INDEX.get((hc, bc))
            if hb_idx is not None:
                base[hb_idx] += sign
            base[15] += sign * (held & s2).bit_count()

            if not (gaps & (gaps - 1)) and gaps:
                dest = gaps.bit_length() - 1
                dest_stack = (code >> (6 * dest)) & 63
                dest_height = TOP_TABLE[dest_stack][1] if dest_stack else -1
                largest_res = 2 if res_large else (1 if res_med else (0 if res_small else -1))

                can_threaten = largest_res > dest_height
                if not can_threaten and allow_moves:
                    for mask in sizes[dest_height + 1:]:
                        if owned & ~line & mask:
                            can_threaten = True
                            break
                if can_threaten:
                    threats |= gaps

                if blockers and allow_moves:
                    below = dest_stack & ((1 << (2 * dest_height)) - 1)
                    if TOP_TABLE[below][0] == side:
                        base[16] += sign

        tc = threats.bit_count()
        if tc >= 2:
            base[18] += sign
        elif tc == 1:
            base[17] += sign

    phi = np.zeros(NUM_FEATURES, dtype=np.float64)
    for j in range(20):
        phi[j] = base[j] * e_frac
        phi[20 + j] = base[j] * l_frac
    phi[40] = e_frac
    phi[41] = l_frac
    for j in range(99):
        phi[42 + j] = pst[j] * e_frac
        phi[42 + 99 + j] = pst[j] * l_frac
    return phi


class SearchTimeout(Exception):
    pass


class TunableJuliaAgent(Agent):
    """High-speed PVS bitboard engine matching julia10 with configurable weights + PST + Opening Book."""

    def __init__(
        self,
        weights: list[float] | np.ndarray | None = None,
        opening_book: dict | None = None,
        time_budget: float = 1.80,
        fixed_depth: int | None = None,
        even_depth_commit: bool = True,
        rng_seed: int | None = None,
    ):
        super().__init__()
        self.name = "TunableJuliaAgent"
        self.turn_count = 0
        self.completed_depth = 0
        self.root_ply = 0
        self.root_preferred_val = None
        self.table = {}
        self.eval_cache = {}
        self.history = {1: {}, 2: {}}
        self.killer_moves = {}
        self.nodes = 0

        self.time_budget = time_budget
        self.fixed_depth = fixed_depth
        self.even_depth_commit = even_depth_commit
        self.opening_book = opening_book or {}
        self.rng = np.random.default_rng(rng_seed) if rng_seed is not None else None

        w = baseline_weights() if weights is None else list(weights)
        self.w_int = [int(round(v)) for v in w]

        # Precompute fallback win_length=3 weights (same as julia10)
        self.fallback_line_weights = {3: (0, 600, 4200, 0), 4: (0, 500, 2000, 6800, 0)}
        self.fallback_blocker = (1000, 385, 148, 57, 22)

        # Precompute PST LUTs for all 16 obstacles in __init__ (~0.3 ms)
        self.pst_luts = tuple(build_pst_luts(self.w_int, obs) for obs in range(16))

        self.cells = CELLS
        self.bits = BITS
        self.full = FULL
        self.centrality = CENTRALITY
        self.lines = LINES_BITMASKS
        self.top = TOP_TABLE
        self.buried = BURIED_TABLE
        self.wins = WINS_TABLES
        self.near = NEAR_TABLES

        self.obstacle = 0
        self.obs_idx = 0
        self.open_squares = FULL
        self.allow_moves = True
        self.active_lines = ()
        self.active_wins = None
        self.active_near = None
        self.deadline = 0.0
        self.cur_pst = self.pst_luts[0]

    def encode(self, board, reserves, player):
        code = obstacle = mine = theirs = 0
        s0 = s1 = s2 = 0
        for i, stack in enumerate(cell for row in board.tolist() for cell in row):
            low, mid, high = stack
            packed = low | (mid << 2) | (high << 4)
            code |= packed << (6 * i)
            bit = BITS[i]
            if low == constants.OBSTACLE:
                obstacle |= bit
                continue
            owner, size, _ = TOP_TABLE[packed]
            if owner:
                if size == 0:
                    s0 |= bit
                elif size == 1:
                    s1 |= bit
                else:
                    s2 |= bit
                if owner == player:
                    mine |= bit
                else:
                    theirs |= bit
        stocks = tuple(
            sum(int(reserves[p, s]) << (2 * s) for s in range(3))
            for p in (player, 3 - player)
        )
        return code, obstacle, mine, theirs, (s0, s1, s2), stocks

    def winning_move(self, code, mine, theirs, sizes, stock, player):
        for line, gap in self.active_near[mine]:
            if gap & self.obstacle:
                continue
            dest = gap.bit_length() - 1
            stack = (code >> (6 * dest)) & 63
            lowest = TOP_TABLE[stack][1] + 1 if stack else 0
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
                        revealed = TOP_TABLE[below][0]
                        if revealed == player:
                            return src, dest, size
                        if bit & line:
                            continue
                        if not revealed or not self.active_wins[(theirs & ~gap) | bit]:
                            return src, dest, size
        return None

    def evaluate(self, code, mine, theirs, sizes, stock, other_stock, player):
        # Fallback for win_length=3 if validator tests alternative rule flags
        if self.win_length != 4:
            return self._evaluate_fallback(code, mine, theirs, sizes, stock, other_stock, player)

        rem_res = (
            (stock & 3) + ((stock >> 2) & 3) + (stock >> 4)
            + (other_stock & 3) + ((other_stock >> 2) & 3) + (other_stock >> 4)
        )
        if rem_res > 16:
            rem_res = 16
        late_res = 16 - rem_res

        if player == 1:
            cache_key = (code, stock, other_stock)
        else:
            cache_key = (code, other_stock, stock)

        w = self.w_int
        tempo = (w[40] * rem_res + w[41] * late_res) >> 4

        cached = self.eval_cache.get(cache_key)
        if cached is not None:
            return (cached if player == 1 else -cached) + tempo

        s0, s1, s2 = sizes
        allow_moves = self.allow_moves
        top = TOP_TABLE
        buried = BURIED_TABLE
        active_lines = self.active_lines
        elo, ehi, llo, lhi = self.cur_pst

        # Fast buried differential over covered squares (s1 | s2)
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

            m0 = owned & s0
            m1 = owned & s1
            m2 = owned & s2
            c0 = m0.bit_count()
            c1 = m1.bit_count()
            c2 = m2.bit_count()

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

                hc = held.bit_count()
                bc = blockers.bit_count()
                hb_off = HB_INDEX.get((hc, bc))
                if hb_off is not None:
                    e_score += w[hb_off]
                    l_score += w[20 + hb_off]

                lc = (held & s2).bit_count()
                if lc:
                    e_score += w[15] * lc
                    l_score += w[35] * lc

                if not (gaps & (gaps - 1)) and gaps:
                    dest = gaps.bit_length() - 1
                    dest_stack = (code >> (6 * dest)) & 63
                    dest_height = top[dest_stack][1] if dest_stack else -1
                    largest_res = 2 if res_large else (1 if res_med else (0 if res_small else -1))

                    can_threaten = largest_res > dest_height
                    if not can_threaten and allow_moves:
                        for mask in sizes[dest_height + 1:]:
                            if owned & ~line & mask:
                                can_threaten = True
                                break
                    if can_threaten:
                        threats |= gaps

                    if blockers and allow_moves:
                        below = dest_stack & ((1 << (2 * dest_height)) - 1)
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
        if player == 1:
            cache_key = (code, stock, other_stock)
        else:
            cache_key = (code, other_stock, stock)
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
                    dh = TOP_TABLE[ds][1] if ds else -1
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
                        if TOP_TABLE[below][0] == side:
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
        opp_s0 = theirs & s0
        opp_s1 = theirs & s1
        targets_by_size = (0, opp_s0, opp_s0 | opp_s1)
        allow_moves = self.allow_moves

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
                    priority = (victim_size << 8) + 64 + (CENTRALITY[dest] << 2) + (2 - size)
                    moves.append((priority, -1, dest, size))
                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    priority = (victim_size << 8) + (CENTRALITY[dest] << 2) + (2 - size)
                    moves.append((priority, bit.bit_length() - 1, dest, size))
        if len(moves) > 1:
            moves.sort(reverse=True)
        return moves

    def generate_ordered(self, mine, theirs, sizes, stock, threat, k0, k1, history_map, exclude=None):
        s0, s1, s2 = sizes
        destinations = self.open_squares & ~(s0 | s1 | s2)
        allow_moves = self.allow_moves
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

                base = (2_000_000 if is_threat_block else 0) + victim_bonus + CENTRALITY[dest] * 200 + size * 100

                if place:
                    m = (-1, dest, size)
                    if m != exclude:
                        sc = base + 8_000 + history_map.get(m, 0)
                        if m == k0:
                            sc += 1_000_000
                        elif m == k1:
                            sc += 500_000
                        scored.append((sc, m))

                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    m = (bit.bit_length() - 1, dest, size)
                    if m != exclude:
                        sc = base + history_map.get(m, 0)
                        if m == k0:
                            sc += 1_000_000
                        elif m == k1:
                            sc += 500_000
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
        active_wins = self.active_wins

        for _, src, dest, size in tactical_moves:
            dest_bit = BITS[dest]
            not_dest = ~dest_bit
            cs0 = s0 & not_dest
            cs1 = s1 & not_dest
            cs2 = s2 & not_dest
            if size == 0:
                cs0 |= dest_bit
            elif size == 1:
                cs1 |= dest_bit
            else:
                cs2 |= dest_bit

            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            child_theirs = theirs & not_dest
            remaining = stock

            if src < 0:
                remaining -= 1 << (2 * size)
            else:
                source_bit = BITS[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0:
                    cs0 ^= source_bit
                elif size == 1:
                    cs1 ^= source_bit
                else:
                    cs2 ^= source_bit

                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = TOP_TABLE[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            continue
                if revealed:
                    if revealed_size == 0:
                        cs0 |= source_bit
                    elif revealed_size == 1:
                        cs1 |= source_bit
                    else:
                        cs2 |= source_bit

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
                if bound == EXACT:
                    return entry_value, preferred
                if bound == LOWER and entry_value >= beta:
                    return entry_value, preferred
                if bound == UPPER and entry_value <= alpha:
                    return entry_value, preferred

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
        active_wins = self.active_wins
        killers = self.killer_moves.get(ply, (None, None))
        history_map = self.history[player]
        searched_any = False

        if preferred is not None:
            src, dest, size = preferred
            dest_bit = BITS[dest]
            not_dest = ~dest_bit
            cs0 = s0 & not_dest
            cs1 = s1 & not_dest
            cs2 = s2 & not_dest
            if size == 0:
                cs0 |= dest_bit
            elif size == 1:
                cs1 |= dest_bit
            else:
                cs2 |= dest_bit

            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            child_theirs = theirs & not_dest
            remaining = stock
            illegal_expose = False

            if src < 0:
                remaining -= 1 << (2 * size)
            else:
                source_bit = BITS[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0:
                    cs0 ^= source_bit
                elif size == 1:
                    cs1 ^= source_bit
                else:
                    cs2 ^= source_bit
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = TOP_TABLE[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            illegal_expose = True
                            val = -mate + 1
                if revealed:
                    if revealed_size == 0:
                        cs0 |= source_bit
                    elif revealed_size == 1:
                        cs1 |= source_bit
                    else:
                        cs2 |= source_bit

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
            dest_bit = BITS[dest]
            not_dest = ~dest_bit
            cs0 = s0 & not_dest
            cs1 = s1 & not_dest
            cs2 = s2 & not_dest
            if size == 0:
                cs0 |= dest_bit
            elif size == 1:
                cs1 |= dest_bit
            else:
                cs2 |= dest_bit

            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            child_theirs = theirs & not_dest
            remaining = stock
            illegal_expose = False

            if src < 0:
                remaining -= 1 << (2 * size)
            else:
                source_bit = BITS[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0:
                    cs0 ^= source_bit
                elif size == 1:
                    cs1 ^= source_bit
                else:
                    cs2 ^= source_bit
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = TOP_TABLE[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            illegal_expose = True
                            val = -mate + 1
                if revealed:
                    if revealed_size == 0:
                        cs0 |= source_bit
                    elif revealed_size == 1:
                        cs1 |= source_bit
                    else:
                        cs2 |= source_bit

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

    def setup_state(self, board, reserves, player):
        code, self.obstacle, mine, theirs, sizes, stocks = self.encode(board, reserves, player)
        self.obs_idx = self.obstacle.bit_length() - 1
        self.cur_pst = self.pst_luts[self.obs_idx]
        self.open_squares = FULL ^ self.obstacle
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        self.active_lines = tuple(line for line in LINES_BITMASKS[self.win_length] if not (line & self.obstacle))
        self.active_wins = WINS_TABLES[self.win_length]
        self.active_near = NEAR_TABLES[self.win_length]
        return code, mine, theirs, sizes, stocks

    def step(self, board, reserves, player, opponent, random_top_k: int = 0):
        self.deadline = perf_counter() + min(self.time_budget, constants.STEP_TIME_LIMIT - 0.20)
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

        code, mine, theirs, sizes, stocks = self.setup_state(board, reserves, player)

        win = self.winning_move(code, mine, theirs, sizes, stocks[0], player)
        if win is not None:
            src, dest, size = win
            return Move(None if src < 0 else CELLS[src], CELLS[dest], size)

        moves = self.generate_raw(mine, sizes, stocks[0])
        if not moves:
            return None

        # Opening Book lookup (only under tournament rules win_length=4, allow_moves=True)
        if self.opening_book and self.win_length == 4 and self.allow_moves and random_top_k <= 1:
            canon_code, chosen_t = canonicalize_state(code, self.obs_idx)
            book_move = self.opening_book.get((canon_code, stocks[0], stocks[1], player))
            if book_move is not None:
                raw_move = inverse_transform_move(book_move, chosen_t)
                if raw_move in moves:
                    src, dest, size = raw_move
                    return Move(None if src < 0 else CELLS[src], CELLS[dest], size)

        # Optional randomized opening diversification for self-play generation
        if random_top_k > 1 and self.rng is not None:
            if self.rng.random() < 0.70:
                # Score legal moves quickly with 1-ply depth and pick softmax among top_k
                scored_root = []
                for mv in moves:
                    src, dest, size = mv
                    db = BITS[dest]
                    nd = ~db
                    s0, s1, s2 = sizes
                    cs0, cs1, cs2 = s0 & nd, s1 & nd, s2 & nd
                    if size == 0: cs0 |= db
                    elif size == 1: cs1 |= db
                    else: cs2 |= db
                    cc = code | (player << (6 * dest + 2 * size))
                    cm, ct = mine | db, theirs & nd
                    rem = stocks[0]
                    if src < 0:
                        rem -= 1 << (2 * size)
                    else:
                        sb = BITS[src]
                        cc ^= player << (6 * src + 2 * size)
                        if size == 0: cs0 ^= sb
                        elif size == 1: cs1 ^= sb
                        else: cs2 ^= sb
                        old_st = (cc >> (6 * src)) & 63
                        rev, rs, _ = TOP_TABLE[old_st]
                        if rev != player:
                            cm ^= sb
                            if rev:
                                ct |= sb
                                if self.active_wins[ct]:
                                    continue
                        if rev:
                            if rs == 0: cs0 |= sb
                            elif rs == 1: cs1 |= sb
                            else: cs2 |= sb
                    val, _ = self.search(cc, ct, cm, (cs0, cs1, cs2), stocks[1], rem, 3 - player, ply + 1, 1, -inf, inf)
                    scored_root.append((-val, mv))
                if scored_root:
                    scored_root.sort(key=lambda x: x[0], reverse=True)
                    top_k = scored_root[:min(random_top_k, len(scored_root))]
                    # Avoid picking blunder far worse than best
                    best_sc = top_k[0][0]
                    near_best = [x for x in top_k if best_sc - x[0] <= 1800]
                    if near_best:
                        idx = int(self.rng.integers(len(near_best)))
                        src, dest, size = near_best[idx][1]
                        return Move(None if src < 0 else CELLS[src], CELLS[dest], size)

        best_move = moves[0]
        even_move = None
        max_depth = constants.MAX_PLIES - ply
        if self.fixed_depth is not None:
            max_depth = min(max_depth, self.fixed_depth)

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
                if not self.even_depth_commit:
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
        return Move(None if src < 0 else CELLS[src], CELLS[dest], size)
