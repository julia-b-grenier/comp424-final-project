"""Student agent: student_agent_julia10

Even-depth-committed 1.80s variant of student_agent_julia9:
1. Same PVS + Integer Evaluation + Eval Cache + Fixed Quiescence + Staged Move Ordering
2. Expanded 1.80s time budget (min(1.80, STEP_TIME_LIMIT - 0.20)) to reach Depth 6 in midgame/endgame
3. Even-depth move commitment: avoids odd-ply horizon optimism unless an odd depth proves a forced
   win/loss or catches a severe (>=3500) tactical refutation of the previous even-depth move
"""
from __future__ import annotations

from math import inf
from time import perf_counter

import constants
from agents.agent import Agent
from helpers import LINES, Move
from store import register_agent

MATE_SCORE = 10_000_000
TABLE_LIMIT = 524_288       # ~2^19 TT entries (fits well under 500MB limit)
EVAL_CACHE_LIMIT = 524_288  # ~2^19 Eval entries
EXACT, LOWER, UPPER = 0, 1, 2
LINE_WEIGHTS = {
    3: (0, 600, 4200, 0),
    4: (0, 500, 2000, 6800, 0),
}
# Exact integer approximation of round(1000 / (2.6 ** b)) for b = 0, 1, 2, 3, 4
BLOCKER_FACTOR = (1000, 385, 148, 57, 22)
BOARD_BITS = 6 * (constants.BOARD_SIZE ** 2)  # 96 bits for 4x4


class SearchTimeout(Exception):
    """Raised when the step time budget is exhausted."""
    pass


@register_agent("student_agent_julia10")
class StudentAgent(Agent):
    """1.80s PVS bitboard engine with even-depth commitment, eval cache, and fixed quiescence."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgentJulia10"
        self.turn_count = 0
        self.completed_depth = 0
        self.root_ply = 0
        self.root_preferred_val = None
        self.table = {}
        self.eval_cache = {}
        self.history = {1: {}, 2: {}}
        self.killer_moves = {}
        self.nodes = 0

        # Precompute board indexing and bitmasks
        self.cells = tuple(
            (r, c) for r in range(constants.BOARD_SIZE)
            for c in range(constants.BOARD_SIZE)
        )
        self.bits = tuple(1 << i for i in range(len(self.cells)))
        self.full = (1 << len(self.cells)) - 1
        self.centrality = tuple(
            min(r, constants.BOARD_SIZE - 1 - r) + min(c, constants.BOARD_SIZE - 1 - c)
            for r, c in self.cells
        )
        indexes = {cell: i for i, cell in enumerate(self.cells)}
        self.lines = {
            length: tuple(sum(self.bits[indexes[cell]] for cell in line) for line in lines)
            for length, lines in LINES.items()
        }

        # 64-entry precomputed decoder for 6-bit stacks:
        # stack = (low | mid<<2 | high<<4). Each value is 0=EMPTY, 1=P1, 2=P2, 3=OBSTACLE
        # Returns (top_owner, top_size, below_stack)
        top_table = []
        for stack in range(64):
            high = (stack >> 4) & 3
            mid = (stack >> 2) & 3
            low = stack & 3
            if high:
                owner, size = high, 2
                below = stack & 15
            elif mid:
                owner, size = mid, 1
                below = stack & 3
            elif low:
                owner, size = low, 0
                below = 0
            else:
                owner, size, below = 0, 0, 0
            top_table.append((owner, size, below))
        self.top = tuple(top_table)

        # Precompute win-tables and near-win tables (65536 entries for 16-bit masks)
        self.wins = {}
        self.near = {}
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

    # ------------------------------------------------------------------
    # Encoding & State Conversion
    # ------------------------------------------------------------------
    def encode(self, board, reserves, player):
        """Encode stacks and reserves into compact bitmasks and integer codes."""
        code = obstacle = mine = theirs = 0
        s0 = s1 = s2 = 0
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

    # ------------------------------------------------------------------
    # Tactical Fast Checks
    # ------------------------------------------------------------------
    def winning_move(self, code, mine, theirs, sizes, stock, player):
        """O(1) search for an immediate winning line completion."""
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

    # ------------------------------------------------------------------
    # Static Evaluation: Cached Integer-Scaled Combinatorial Heuristic
    # ------------------------------------------------------------------
    def evaluate(self, code, mine, theirs, sizes, stock, other_stock, player):
        # Antisymmetric canonical cache key relative to Player 1
        if player == 1:
            cache_key = (code, stock, other_stock)
        else:
            cache_key = (code, other_stock, stock)

        cached = self.eval_cache.get(cache_key)
        if cached is not None:
            return cached if player == 1 else -cached

        total = 0
        small_mask, med_mask, large_mask = sizes
        allow_moves = self.allow_moves
        weights = self.weights
        top = self.top
        active_lines = self.active_lines

        for owned, opposing, reserve, side, sign in (
            (mine, theirs, stock, player, 1),
            (theirs, mine, other_stock, 3 - player, -1),
        ):
            res_small = reserve & 3
            res_med = (reserve >> 2) & 3
            res_large = reserve >> 4

            score = (
                100 * res_small + 220 * res_med + 480 * res_large
                + 140 * (owned & small_mask).bit_count()
                + 320 * (owned & med_mask).bit_count()
                + 600 * (owned & large_mask).bit_count()
            )

            threats = 0
            avail_large = res_large + ((owned & large_mask).bit_count() if allow_moves else 0)
            avail_med = res_med + ((owned & med_mask).bit_count() if allow_moves else 0)

            for line in active_lines:
                held = owned & line
                if not held:
                    continue
                gaps = line ^ held
                blockers = opposing & gaps

                if blockers & large_mask:
                    continue

                med_blockers = (blockers & med_mask).bit_count()
                if med_blockers > avail_large:
                    continue

                small_blockers = (blockers & small_mask).bit_count()
                if med_blockers + small_blockers > avail_large + avail_med:
                    continue

                val = weights[held.bit_count()] + 450 * (held & large_mask).bit_count()
                score += (val * BLOCKER_FACTOR[blockers.bit_count()]) // 1000

                if not (gaps & (gaps - 1)) and gaps:
                    dest = gaps.bit_length() - 1
                    dest_stack = (code >> (6 * dest)) & 63
                    dest_height = top[dest_stack][1] if dest_stack else -1
                    largest_res = 2 if res_large else (1 if res_med else (0 if res_small else -1))

                    can_threaten = (largest_res > dest_height)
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
                            score += 2400

            threat_count = threats.bit_count()
            fork_bonus = 12000 if threat_count >= 2 else (4200 * threat_count)
            total += sign * (score + fork_bonus)

        if len(self.eval_cache) < EVAL_CACHE_LIMIT:
            self.eval_cache[cache_key] = total if player == 1 else -total

        return total

    # ------------------------------------------------------------------
    # Move Generation (Full & Opponent-Only Captures)
    # ------------------------------------------------------------------
    def generate_captures(self, mine, theirs, sizes, stock):
        """Generate only gobbling moves targeting OPPONENT pieces (ordered by tactical value)."""
        moves = []
        s0, s1, s2 = sizes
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
                    # Prefer high victim size, reserve placement, central square
                    priority = (victim_size << 8) + 64 + (self.centrality[dest] << 2) + (2 - size)
                    moves.append((priority, -1, dest, size))
                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    priority = (victim_size << 8) + (self.centrality[dest] << 2) + (2 - size)
                    moves.append((priority, bit.bit_length() - 1, dest, size))

        if len(moves) > 1:
            moves.sort(reverse=True)
        return moves

    def generate_ordered(self, mine, theirs, sizes, stock, threat, k0, k1, history_map, exclude=None):
        """Generate legal moves and score them in one pass without closure overhead."""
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

                # Base destination & tactical classification
                is_threat_block = (dest == threat_dest or dest == threat_src)
                if gap & theirs:
                    victim_bonus = 90_000 if (gap & s1) else 75_000
                elif gap & mine:
                    victim_bonus = -25_000  # Penalize covering own pieces
                else:
                    victim_bonus = 0

                base = (2_000_000 if is_threat_block else 0) + victim_bonus + centrality[dest] * 200 + size * 100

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
        """Fast raw move list (used at root / empty-move checks)."""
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
    # Quiescence Search (Opponent-Gobble Tactical Exchange Resolution)
    # ------------------------------------------------------------------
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

        # Delta pruning: max realistic swing of a single non-mate gobble is well under 18,000
        # unless opponent already has a 3-in-a-row, wait - gobble could complete a win!
        # Keep safe: only resolve opponent gobbles (no self-gobbles)
        tactical_moves = self.generate_captures(mine, theirs, sizes, stock)
        if not tactical_moves:
            return stand_pat

        s0, s1, s2 = sizes
        bits = self.bits
        top = self.top
        active_wins = self.active_wins
        opp = 3 - player

        for _, src, dest, size in tactical_moves:
            dest_bit = bits[dest]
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

    # ------------------------------------------------------------------
    # Principal Variation Search (PVS) with Staged Move Ordering & TT
    # ------------------------------------------------------------------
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
        bits = self.bits
        top = self.top
        active_wins = self.active_wins
        killers = self.killer_moves.get(ply, (None, None))
        history_map = self.history[player]
        searched_any = False

        # Stage 1: Try TT preferred move BEFORE generating/sorting all moves!
        if preferred is not None:
            src, dest, size = preferred
            dest_bit = bits[dest]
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

        # Stage 2: Generate & order remaining legal moves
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
                    # Full window for first move
                    val, _ = self.search(
                        child_code, child_theirs, child_mine, child_sizes,
                        other_stock, remaining, opp, ply + 1, depth - 1, -beta, -alpha
                    )
                    val = -val
                else:
                    # Principal Variation Search (lossless zero-window search on integer scores)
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

    # ------------------------------------------------------------------
    # Step Interface: Time Management & Iterative Deepening
    # ------------------------------------------------------------------
    def step(self, board, reserves, player, opponent):
        self.deadline = perf_counter() + min(1.80, constants.STEP_TIME_LIMIT - 0.20)
        self.nodes = 0
        self.completed_depth = 0
        self.killer_moves.clear()

        # Decay history scores across turns so stale opening preferences fade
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
        self.open_squares = self.full ^ self.obstacle
        self.allow_moves = constants.ALLOW_MOVES
        length = constants.WIN_LENGTH
        self.active_lines = tuple(line for line in self.lines[length] if not (line & self.obstacle))
        self.active_wins = self.wins[length]
        self.active_near = self.near[length]
        self.weights = LINE_WEIGHTS[length]

        # Immediate root win check
        win = self.winning_move(code, mine, theirs, sizes, stocks[0], player)
        if win is not None:
            src, dest, size = win
            return Move(None if src < 0 else self.cells[src], self.cells[dest], size)

        moves = self.generate_raw(mine, sizes, stocks[0])
        if not moves:
            return None

        best_move = moves[0]
        even_move = None
        max_depth = constants.MAX_PLIES - ply

        # Iterative Deepening with Even-Depth Commitment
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
                    # Only override solid even-depth move on odd depth if it prevents a major tactical loss
                    if self.root_preferred_val <= -MATE_SCORE + constants.MAX_PLIES or (score - self.root_preferred_val) >= 3500:
                        even_move = move
                        best_move = move

        src, dest, size = best_move
        return Move(None if src < 0 else self.cells[src], self.cells[dest], size)
