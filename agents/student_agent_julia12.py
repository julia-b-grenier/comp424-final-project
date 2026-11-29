"""Student agent: student_agent_julia12

Search-depth upgrade over student_agent_julia11 combining:
1. Identical cleaned 96-bit bitboard, lossless PVS, staged move ordering, opponent-only quiescence,
   262,144-entry TT/eval cache, and safe 1.78s time budget
2. Safe Late Move Reductions (LMR): reduces late quiet moves (non-TT, non-killer, non-gobble,
   non-threat) at depth >= 3 to depth - 2 / depth - 3 with full re-search whenever val > alpha
3. Horizon Threat Extension: extends +1 ply when defending an immediate opponent winning threat
   near the search leaves (depth <= 1), capped to prevent runaway recursion
"""
from __future__ import annotations

from math import inf
from time import perf_counter

import constants
from agents.agent import Agent
from helpers import LINES, Move
from store import register_agent

MATE_SCORE = 10_000_000   # Base win/loss score; subtract ply so faster mates rank higher
TABLE_LIMIT = 262_144     # Max transposition table entries (~2^18)
EVAL_CACHE_LIMIT = 262_144  # Max cached static evaluations (~2^18)
EXACT, LOWER, UPPER = 0, 1, 2  # TT bounds: exact, fail-high lower bound (>= beta), fail-low upper bound (<= alpha)
TIME_BUDGET = 1.78        # Target search cap (s), leaving ~220ms buffer below 2.0s limit

# Heuristic line score table [held_count][blocker_count] for WIN_LENGTH=4 (~2.6x decay per blocker)
HB_WEIGHTS_4 = (
    (0, 0, 0, 0, 0),
    (500, 192, 74, 28, 0),
    (2000, 770, 296, 0, 0),
    (6800, 2618, 0, 0, 0),
    (0, 0, 0, 0, 0),
)
# Fallback line weights & blocker attenuation (*1000 integer scale) if WIN_LENGTH=3
LINE_WEIGHTS_3 = (0, 600, 4200, 0)
BLOCKER_FACTOR_3 = (1000, 385, 148, 57, 22)


class SearchTimeout(Exception):
    """Raised when the step time budget is exhausted."""
    pass


@register_agent("student_agent_julia12")
class StudentAgent(Agent):
    """High-speed PVS bitboard engine with Safe LMR and Horizon Threat Extensions."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgentJulia12"
        self.turn_count = 0
        self.completed_depth = 0
        self.table = {}              # Transposition table: (code, stock, other_stock, player) -> entry
        self.eval_cache = {}         # Antisymmetric eval cache normalized to P1's perspective
        self.history = {1: {}, 2: {}}  # Cutoff history heuristic per player: move -> score
        self.killer_moves = {}       # Dual killer slots per ply: ply -> (k0, k1)
        self.nodes = 0

        # Precompute 4x4 square coordinates, 1-hot bitmasks, and Manhattan centrality
        self.cells = tuple(
            (r, c) for r in range(constants.BOARD_SIZE)
            for c in range(constants.BOARD_SIZE)
        )
        self.bits = tuple(1 << i for i in range(16))
        self.full = (1 << 16) - 1  # All 16 squares set
        self.centrality = tuple(
            min(r, constants.BOARD_SIZE - 1 - r) + min(c, constants.BOARD_SIZE - 1 - c)
            for r, c in self.cells
        )
        indexes = {cell: i for i, cell in enumerate(self.cells)}
        self.lines = {
            length: tuple(sum(self.bits[indexes[cell]] for cell in line) for line in lines)
            for length, lines in LINES.items()
        }

        # Decode every 6-bit cell stack (low | mid<<2 | high<<4) -> (top_owner, top_size, below_stack)
        top_table = []
        for stack in range(64):
            high, mid, low = (stack >> 4) & 3, (stack >> 2) & 3, stack & 3
            if high:
                owner, size, below = high, 2, stack & 15
            elif mid:
                owner, size, below = mid, 1, stack & 3
            elif low:
                owner, size, below = low, 0, 0
            else:
                owner = size = below = 0
            top_table.append((owner, size, below))
        self.top = tuple(top_table)

        # Precompute O(1) win & 1-away threat tables over all 2^16 occupancy masks
        self.wins = {}
        self.near = {}
        for length, lines in self.lines.items():
            wins = bytearray(self.full + 1)
            near = [[] for _ in wins]
            for line in lines:
                extras = self.full ^ line
                rest = extras
                # Enumerate all subsets of non-line squares containing this winning line
                while True:
                    wins[line | rest] = 1
                    gaps = line
                    # Record each single-gap configuration (line minus one square)
                    while gaps:
                        gap = gaps & -gaps
                        gaps ^= gap
                        near[(line ^ gap) | rest].append((line, gap))
                    if not rest:
                        break
                    rest = (rest - 1) & extras
            self.wins[length] = wins
            self.near[length] = near

    # ------------------------------------------------------------------
    # State Encoding & O(1) Immediate Win Check
    # ------------------------------------------------------------------
    def encode(self, board, reserves, player):
        """Pack 4x4x3 board into a 96-bit int plus 16-bit planar top-piece masks."""
        code = obstacle = mine = theirs = s0 = s1 = s2 = 0
        bits = self.bits
        top = self.top
        for i, stack in enumerate(cell for row in board.tolist() for cell in row):
            low, mid, high = stack
            packed = low | (mid << 2) | (high << 4)  # 6 bits per cell: 2 bits per size
            code |= packed << (6 * i)
            bit = bits[i]
            if low == constants.OBSTACLE:
                obstacle |= bit
                continue
            owner, size, _ = top[packed]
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
        # Pack (S, M, L) reserve counts (0..3) into 6 bits per player
        stocks = tuple(
            sum(int(reserves[p, s]) << (2 * s) for s in range(3))
            for p in (player, 3 - player)
        )
        return code, obstacle, mine, theirs, (s0, s1, s2), stocks

    def winning_move(self, code, mine, theirs, sizes, stock, player):
        """Return an immediate legal winning move if `player` has a 1-gap line completion."""
        obstacle = self.obstacle
        top = self.top
        allow_moves = self.allow_moves
        active_wins = self.active_wins
        for line, gap in self.active_near[mine]:
            if gap & obstacle:
                continue
            dest = gap.bit_length() - 1
            stack = (code >> (6 * dest)) & 63
            lowest = top[stack][1] + 1 if stack else 0  # Minimum piece size needed to occupy/gobble dest
            for size in range(lowest, 3):
                # Reserve drop never uncovers an opponent line underneath
                if (stock >> (2 * size)) & 3:
                    return -1, dest, size
                if allow_moves:
                    sources = mine & sizes[size]
                    while sources:
                        bit = sources & -sources
                        sources ^= bit
                        src = bit.bit_length() - 1
                        below = (code >> (6 * src)) & ((1 << (2 * size)) - 1)
                        revealed = top[below][0]
                        if revealed == player:
                            return src, dest, size  # Uncovering our own piece keeps src controlled
                        if bit & line:
                            continue  # Moving a piece off its own near-line breaks the 4-in-a-row
                        # Legal iff uncovering `below` doesn't complete an opponent win at `src`
                        if not revealed or not active_wins[(theirs & ~gap) | bit]:
                            return src, dest, size
        return None

    # ------------------------------------------------------------------
    # Fast Cached Combinatorial Evaluation
    # ------------------------------------------------------------------
    def evaluate(self, code, mine, theirs, sizes, stock, other_stock, player):
        """Return antisymmetric integer heuristic score from `player`'s perspective."""
        # Normalize cache key to Player 1's view; negate on Player 2 hit
        cache_key = (code, stock, other_stock) if player == 1 else (code, other_stock, stock)
        cached = self.eval_cache.get(cache_key)
        if cached is not None:
            return cached if player == 1 else -cached

        total = 0
        s0, s1, s2 = sizes
        allow_moves = self.allow_moves
        top = self.top
        active_lines = self.active_lines
        win_len = self.win_length

        # Evaluate both players identically (mine - theirs)
        for owned, opposing, reserve, side, sign in (
            (mine, theirs, stock, player, 1),
            (theirs, mine, other_stock, 3 - player, -1),
        ):
            res_small = reserve & 3
            res_med = (reserve >> 2) & 3
            res_large = reserve >> 4

            # Visible top pieces controlled on the board by size
            c0 = (owned & s0).bit_count()
            c1 = (owned & s1).bit_count()
            c2 = (owned & s2).bit_count()

            # Reserve material + active board-top premiums
            score = (
                100 * res_small + 220 * res_med + 480 * res_large
                + 140 * c0 + 320 * c1 + 600 * c2
            )

            threats = 0
            # Max attackers available to gobble opponent blockers on a line
            avail_large = res_large + (c2 if allow_moves else 0)
            avail_med = res_med + (c1 if allow_moves else 0)

            for line in active_lines:
                held = owned & line
                if not held:
                    continue
                gaps = line ^ held
                blockers = opposing & gaps

                # Combinatorial unblockability pruning: skip lines permanently blocked
                if blockers & s2:
                    continue  # Large blockers can never be gobbled
                med_blockers = (blockers & s1).bit_count()
                if med_blockers > avail_large:
                    continue  # Too many Medium blockers for our Large supply
                small_blockers = (blockers & s0).bit_count()
                if med_blockers + small_blockers > avail_large + avail_med:
                    continue  # Total blockers exceed combined M+L gobblers

                if win_len == 4:
                    score += HB_WEIGHTS_4[held.bit_count()][blockers.bit_count()]
                    score += 350 * (held & s2).bit_count()  # Extra bonus for Large anchors on live lines
                else:
                    val = LINE_WEIGHTS_3[held.bit_count()] + 450 * (held & s2).bit_count()
                    score += (val * BLOCKER_FACTOR_3[blockers.bit_count()]) // 1000

                # Single-gap check: gaps & (gaps - 1) == 0 tests exact 1-bit popcount
                if not (gaps & (gaps - 1)) and gaps:
                    dest = gaps.bit_length() - 1
                    ds = (code >> (6 * dest)) & 63
                    dh = top[ds][1] if ds else -1  # Top piece height at gap (-1 if empty)
                    lr = 2 if res_large else (1 if res_med else (0 if res_small else -1))

                    # Check if a reserve or off-line board piece can strictly cover `dh`
                    ct = lr > dh
                    if not ct and allow_moves:
                        for mask in sizes[dh + 1:]:
                            if owned & ~line & mask:
                                ct = True
                                break
                    if ct:
                        threats |= gaps

                    # Pinning trap bonus: gap blocker sits directly over our own piece
                    if blockers and allow_moves:
                        below = ds & ((1 << (2 * dh)) - 1)
                        if top[below][0] == side:
                            score += 2400

            # Multi-threat fork bonus (>=2 distinct threat cells) vs single threat
            tc = threats.bit_count()
            if tc >= 2:
                score += 12000
            elif tc == 1:
                score += 4200
            total += sign * score

        if len(self.eval_cache) < EVAL_CACHE_LIMIT:
            self.eval_cache[cache_key] = total if player == 1 else -total
        return total

    # ------------------------------------------------------------------
    # Move Generation
    # ------------------------------------------------------------------
    def generate_captures(self, mine, theirs, sizes, stock):
        """Generate MVV-sorted opponent gobbles (excludes self-covers to bound quiescence)."""
        moves = []
        s0, s1, _ = sizes
        opp_s0, opp_s1 = theirs & s0, theirs & s1
        targets_by_size = (0, opp_s0, opp_s0 | opp_s1)  # Medium hits Small; Large hits S or M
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
                # Sort priority: victim size >> reserve bonus (+64) >> centrality >> smaller attacker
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
        """Generate legal moves (except TT `exclude`) ordered by tactics, killers, and history."""
        s0, s1, s2 = sizes
        # Small (size=0) can only land on empty unobstructed squares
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

                # Prioritize blocking opponent's 1-away threat, then opponent gobbles; penalize self-covers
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
                        sc = base + 8_000 + history_map.get(m, 0)  # Prefer reserve drops over shuffles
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

            # Larger size (size+1) may also gobble current-size top pieces
            destinations |= sizes[size]

        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    def generate_raw(self, mine, sizes, stock):
        """Return unordered list of pseudo-legal (src, dest, size) moves."""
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

    # ------------------------------------------------------------------
    # Quiescence & PVS with Safe LMR + Threat Extensions
    # ------------------------------------------------------------------
    def quiescence(self, code, mine, theirs, sizes, stock, other_stock, player, ply, alpha, beta, q_depth=2):
        """Resolve volatile opponent-gobbling exchanges past depth 0 to curb horizon errors."""
        self.nodes += 1
        if (self.nodes & 127) == 0 and perf_counter() >= self.deadline:
            raise SearchTimeout

        mate = MATE_SCORE - ply
        if self.active_wins[mine]:
            return mate
        if self.active_wins[theirs]:
            return -mate

        # Stand-pat baseline: assuming player has at least a non-capture quiet alternative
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
            # Update destination top mask & packed stack bits
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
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
                remaining -= 1 << (2 * size)  # Decrement reserve count for size
            else:
                # Lift piece from `src` and reveal whatever lies underneath
                source_bit = bits[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0:
                    cs0 ^= source_bit
                elif size == 1:
                    cs1 ^= source_bit
                else:
                    cs2 ^= source_bit

                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = top[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            continue  # Lifting self-pins / gives opponent 4-in-a-row -> skip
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

    def search(self, code, mine, theirs, sizes, stock, other_stock, player, ply, depth, alpha, beta, ext_left=2):
        """Negamax PVS with normalized TT, Safe LMR, and bounded horizon threat extensions."""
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

        # TT probe (ply omitted from key so transpositions share subtrees across depths)
        key = (code, stock, other_stock, player)
        entry = self.table.get(key)
        preferred = None
        if entry:
            entry_depth, entry_value, bound, preferred = entry
            # Un-normalize mate distance relative to current node's ply
            if abs(entry_value) > MATE_SCORE - constants.MAX_PLIES:
                entry_value = (entry_value - ply) if entry_value > 0 else (entry_value + ply)
            if entry_depth >= depth:
                if bound == EXACT:
                    return entry_value, preferred
                if bound == LOWER and entry_value >= beta:
                    return entry_value, preferred
                if bound == UPPER and entry_value <= alpha:
                    return entry_value, preferred

        # O(1) immediate winning-move shortcut before generation or depth-0 drop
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
        active_near = self.active_near
        killers = self.killer_moves.get(ply, (None, None))
        history_map = self.history[player]
        searched_any = False
        move_count = 0

        # Horizon Threat Extension: extend +1 ply at depth 1 when defending an immediate win
        opponent_threat = self.winning_move(code, theirs, mine, sizes, other_stock, opp)
        in_threat = opponent_threat is not None
        if in_threat and depth == 1 and ext_left > 0:
            next_depth = 1
            child_ext = ext_left - 1
        else:
            next_depth = depth - 1
            child_ext = ext_left

        # Stage 1: Test TT preferred move before generating/sorting moves
        if preferred is not None:
            src, dest, size = preferred
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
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
                source_bit = bits[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0:
                    cs0 ^= source_bit
                elif size == 1:
                    cs1 ^= source_bit
                else:
                    cs2 ^= source_bit
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = top[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            illegal_expose = True  # Exposes opponent win -> loses immediately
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
                    other_stock, remaining, opp, ply + 1, next_depth, -beta, -alpha, child_ext
                )
                val = -val

            searched_any = True
            move_count = 1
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

        # Stage 2: Order remaining moves
        ordered_moves = self.generate_ordered(
            mine, theirs, sizes, stock, opponent_threat,
            killers[0], killers[1], history_map, exclude=preferred
        )

        if not ordered_moves and not searched_any:
            # With ALLOW_MOVES=True, having zero moves loses; otherwise check pass/stalemate
            if self.allow_moves:
                return -mate, None
            if not self.generate_raw(theirs, sizes, other_stock):
                return 0, None
            val, _ = self.search(code, theirs, mine, sizes, other_stock, stock,
                                 opp, ply + 1, next_depth, -beta, -alpha, child_ext)
            return -val, None

        k0, k1 = killers
        is_pv = (beta - alpha) > 1
        lmr_min_idx = 8 if is_pv else 5  # Protect more siblings inside exact PV windows
        had_near_before = bool(active_near[mine])

        for move in ordered_moves:
            # Apply move bits and reject moves that uncover an opponent 4-in-a-row
            src, dest, size = move
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            is_gobble = bool(dest_bit & theirs)

            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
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
                source_bit = bits[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0:
                    cs0 ^= source_bit
                elif size == 1:
                    cs1 ^= source_bit
                else:
                    cs2 ^= source_bit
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
                    if revealed_size == 0:
                        cs0 |= source_bit
                    elif revealed_size == 1:
                        cs1 |= source_bit
                    else:
                        cs2 |= source_bit

            if not illegal_expose:
                child_sizes = (cs0, cs1, cs2)
                if not searched_any:
                    # First searched move receives full [alpha, beta] window
                    val, _ = self.search(
                        child_code, child_theirs, child_mine, child_sizes,
                        other_stock, remaining, opp, ply + 1, next_depth, -beta, -alpha, child_ext
                    )
                    val = -val
                else:
                    # Safe LMR: only reduce late quiet moves that don't defend/gobble/create threats
                    do_lmr = (
                        depth >= 3
                        and move_count >= lmr_min_idx
                        and not in_threat
                        and not is_gobble
                        and move != k0
                        and move != k1
                        and (had_near_before or not active_near[child_mine])
                    )
                    if do_lmr:
                        red = 2 if (depth >= 5 and move_count >= 14) else 1
                        red_depth = next_depth - red
                        if red_depth < 1:
                            red_depth = 1
                        # Reduced null-window probe; re-search full depth if it beats alpha
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, red_depth, -alpha - 1, -alpha, child_ext
                        )
                        val = -val
                        if val > alpha:
                            val, _ = self.search(
                                child_code, child_theirs, child_mine, child_sizes,
                                other_stock, remaining, opp, ply + 1, next_depth, -alpha - 1, -alpha, child_ext
                            )
                            val = -val
                    else:
                        # Standard PVS zero-window probe
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, next_depth, -alpha - 1, -alpha, child_ext
                        )
                        val = -val

                    # PVS full-window re-search on fail-high inside (alpha, beta)
                    if alpha < val < beta:
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, next_depth, -beta, -alpha, child_ext
                        )
                        val = -val

            searched_any = True
            move_count += 1
            if val > best_val:
                best_val = val
                best_move = move
            if val > alpha:
                alpha = val
            if alpha >= beta:
                # Record killer slot and quadratic depth history bonus on beta cutoff
                if move != k0:
                    self.killer_moves[ply] = (move, k0)
                history_map[move] = history_map.get(move, 0) + depth * depth
                break

        bound = UPPER if best_val <= initial_alpha else (LOWER if best_val >= beta else EXACT)
        norm_best = best_val
        if abs(best_val) > MATE_SCORE - constants.MAX_PLIES:
            norm_best = (best_val + ply) if best_val > 0 else (best_val - ply)

        # Depth-preferred TT replacement preserves deeper nodes when table fills
        if not entry or depth >= entry[0] or len(self.table) < TABLE_LIMIT:
            self.table[key] = (depth, norm_best, bound, best_move)

        return best_val, best_move

    # ------------------------------------------------------------------
    # Step Interface
    # ------------------------------------------------------------------
    def step(self, board, reserves, player, opponent):
        """Run iterative-deepening PVS within a safe 1.78s budget and return Move."""
        self.deadline = perf_counter() + min(TIME_BUDGET, constants.STEP_TIME_LIMIT - 0.22)
        self.nodes = 0
        self.completed_depth = 0
        self.killer_moves.clear()

        # Halve history scores each turn so stale opening preferences fade
        hmap = self.history[player]
        for k in list(hmap):
            v = hmap[k] >> 1
            if v:
                hmap[k] = v
            else:
                del hmap[k]

        ply = 2 * self.turn_count + player - 1
        self.turn_count += 1

        code, self.obstacle, mine, theirs, sizes, stocks = self.encode(board, reserves, player)
        self.open_squares = self.full ^ self.obstacle
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        # Keep only winning lines unobstructed by this game's obstacle
        self.active_lines = tuple(line for line in self.lines[self.win_length] if not (line & self.obstacle))
        self.active_wins = self.wins[self.win_length]
        self.active_near = self.near[self.win_length]

        # Immediate root win check
        win = self.winning_move(code, mine, theirs, sizes, stocks[0], player)
        if win is not None:
            src, dest, size = win
            return Move(None if src < 0 else self.cells[src], self.cells[dest], size)

        moves = self.generate_raw(mine, sizes, stocks[0])
        if not moves:
            return None

        best_move = moves[0]  # Safe fallback if depth 1 ever times out

        # Iterative deepening up to game ply horizon
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                score, move = self.search(
                    code, mine, theirs, sizes, *stocks,
                    player, ply, depth, -inf, inf
                )
            except SearchTimeout:
                break  # Keep best_move from the last fully completed iteration

            if move is not None:
                best_move = move
                self.completed_depth = depth

            if abs(score) >= MATE_SCORE - constants.MAX_PLIES:
                break  # Stop early once a forced win/loss is proven

        src, dest, size = best_move
        return Move(None if src < 0 else self.cells[src], self.cells[dest], size)
