"""Student agent: student_agent_julia11

Trained & optimized PVS bitboard engine (winner=gen2_book, score=100.0%):
1. Same ultra-fast 96-bit bitboard, lossless PVS, staged move ordering, opponent-only quiescence, & 524K TT/eval cache
2. Even-depth move commitment at 1.78s budget (eliminating odd-ply horizon optimism)
3. Learned Tapered Evaluation (Early/Mid/Late phase interpolation, learned Tempo & Trapped-Piece features)
4. Learned Canonical 3-Orbit Obstacle-Specific & Phase-Specific Piece-Square Table (precomputed O(1) half-board LUTs)
5. Compressed D4-Canonical Depth-6/8 Opening Book (13 entries, decoded in __init__)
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
TIME_BUDGET = 1.78

WEIGHTS_INT = (130, 130, 1200, 272, 800, 350, 1500, 400, 0, 28, 2177, 1347, 790, 4534, 2744, 11, 2400, 1991, 12000, -150, 50, 130, 1082, 60, 728, 350, 1196, 370, 0, 28, 2232, 1869, 1797, 3853, 1717, 0, 527, 1336, 12000, -150, -104, 28, 24, 0, 0, 23, 3, 14, -83, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 4, 4, 0, 0, 15, 0, 0, 0, 0, -36, 15, 146, 8, 24, -14, 65, 11, -71, -22, 123, 15, 30, -167, -1, 0, -8, 79, 0, -12, 0, -61, 102, 0, 1, 25, 0, 0, -160, 19, 2, -19, -6, -125, -25, -48, -89, -1, 203, -42, 153, 9, -9, 0, -86, -92, 0, -187, 27, -62, 23, 402, -33, -217, -7, 31, 191, 52, 0, -126, 69, -11, 0, -137, 111, -124, 155, -150, -113, -38, -138, 25, -11, -99, 140, 0, 0, 53, 0, 0, 4, -72, -69, 207, 26, 0, 0, 0, -14, -30, 55, -12, 0, 0, -21, 0, 0, 0, 0, 106, -312, 409, -127, 168, -35, -214, -124, -34, 100, 155, -20, 12, -157, 42, 52, -21, 26, -91, 54, 14, -69, 80, 16, -10, -35, 0, 0, 82, 26, 60, -108, -7, 115, -143, -204, -46, 326, 57, 291, -321, -95, -73, 0, -113, -57, 145, -27, -71, 42, -42, 258, -38, -3, -10, 34, -47, 105, 0, 63, 69, -28, 0, -193, -161, 107)

HB_INDEX = {
    (1, 0): 6, (1, 1): 7, (1, 2): 8, (1, 3): 9,
    (2, 0): 10, (2, 1): 11, (2, 2): 12,
    (3, 0): 13, (3, 1): 14,
}

T_INV = (0, 3, 2, 1, 4, 5, 6, 7)

BOOK_B85 = (
    'c-m`Vnd-~P00y;FG&H>Jz3qUIv1E$Ze<1K?^JZ$F0ur?bLQGM8AVd@OJ;0A@1Q%Qw#SDZniXjl;E;f6Rix`3C=y@~2<Tz2~ti81{<XC|+=nh~;'
    'kwS3<suYStm{Bd$_m;<W$N_##Ij{#x^#I8|es2'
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


@register_agent("student_agent_julia11")
class StudentAgent(Agent):
    """Tuned PVS bitboard engine with obstacle-specific PST and D4-canonical opening book."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgentJulia11"
        self.turn_count = 0
        self.completed_depth = 0
        self.root_ply = 0
        self.root_preferred_val = None
        self.table = {}
        self.eval_cache = {}
        self.history = {1: {}, 2: {}}
        self.killer_moves = {}
        self.nodes = 0

        self.cells = tuple((r, c) for r in range(constants.BOARD_SIZE) for c in range(constants.BOARD_SIZE))
        self.bits = tuple(1 << i for i in range(16))
        self.full = (1 << 16) - 1
        self.centrality = tuple(min(r, 3 - r) + min(c, 3 - c) for r, c in self.cells)
        indexes = {cell: i for i, cell in enumerate(self.cells)}
        self.lines = {
            length: tuple(sum(self.bits[indexes[cell]] for cell in line) for line in lines)
            for length, lines in LINES.items()
        }

        # Precompute D4 symmetry transforms & 3-orbit obstacle mapping
        self.cell_map = tuple(
            tuple(_apply_rc(idx // 4, idx % 4, t)[0] * 4 + _apply_rc(idx // 4, idx % 4, t)[1] for idx in range(16))
            for t in range(8)
        )
        orbit_canon = (0, 1, 5)
        orbit_self_sym = ((0, 4), (0,), (0, 4))
        canon_to_sym = {}
        next_sym = 0
        for orb in range(3):
            c_obs = orbit_canon[orb]
            seen = set()
            for cidx in range(16):
                if cidx == c_obs or cidx in seen:
                    continue
                grp = sorted({self.cell_map[t][cidx] for t in orbit_self_sym[orb]})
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
        self.wins, self.near = {}, {}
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
        self.opening_book = pickle.loads(zlib.decompress(base64.b85decode(BOOK_B85))) if BOOK_B85 else {}
        self.fallback_line_weights = {3: (0, 600, 4200, 0), 4: (0, 500, 2000, 6800, 0)}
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
                if (depth & 1) == 0:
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
