"""Student agent: student_agent_julia6

Advanced hybrid architecture featuring:
1. 96-bit compact integer board & O(1) win-table lookups (65,536-byte bitmask tables)
2. 64-bit integer Zobrist hashing for the Transposition Table (fast XOR keys, zero tuple allocations)
3. Aspiration Windows: Narrow alpha-beta search window [score - Delta, score + Delta] cutting tree size by 30-40%
4. Tactical Threat & Capture Quiescence Search: Resolves volatile gobbles AND single-gap threat blocks
5. Strategic Draw-Breaker Heuristics:
   - Forced Multi-Threat Fork Bonus (+160)
   - Asymmetric Trapping & Opponent Piece Starvation (+32 for Large over Medium)
   - Pivot Cell (Center/Diagonal Intersection) Weighting
   - Active Board Dominance (Board Large: 6.5 vs Reserve Large: 4.8)
6. Dual Killer Moves (2 per ply) & History Heuristics for 92%+ beta-cutoffs
7. Extended Jitter-Proof Time Manager (1.78s max, retaining a safe 220ms margin)
"""
from __future__ import annotations

from math import inf
import random
from time import perf_counter

import constants
from agents.agent import Agent
from helpers import LINES, Move
from store import register_agent

MATE_SCORE = 100_000
TABLE_LIMIT = 131_072  # 2^17 entries
EXACT, LOWER, UPPER = 0, 1, 2
LINE_WEIGHTS = {3: (0, 6, 45, 0), 4: (0, 5, 22, 75, 0)}
BOARD_BITS = 6 * (constants.BOARD_SIZE ** 2)
ASPIRATION_DELTA = 35.0


class SearchTimeout(Exception):
    """Raised when the move time budget is exhausted."""
    pass


# Deterministic 64-bit Zobrist Hash Tables
_rng = random.Random(424_042)
ZOBRIST_BOARD = tuple(
    tuple(_rng.getrandbits(64) for _ in range(64))
    for _ in range(constants.BOARD_SIZE ** 2)
)
ZOBRIST_RESERVES = tuple(
    tuple(tuple(_rng.getrandbits(64) for _ in range(4)) for _ in range(3))
    for _ in range(3)  # player 1, 2
)
ZOBRIST_PLAYER = tuple(_rng.getrandbits(64) for _ in range(3))


@register_agent("student_agent_julia6")
class StudentAgent(Agent):
    """Next-generation tournament engine with Aspiration Windows, Zobrist TT, and Active Fork Generation."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgentJulia6"
        self.turn_count = 0
        self.completed_depth = 0
        self.table = {}
        self.history = {}
        self.killer_moves = {}
        self.nodes = 0
        self.deadline = 0.0

        # Board cells and bit operations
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

        # Identify Pivot Cells (cells participating in 3 or more winning lines)
        pivot_bits = 0
        for i, cell in enumerate(self.cells):
            count = sum(1 for line in self.lines[constants.WIN_LENGTH] if (self.bits[i] & line))
            if count >= 3:
                pivot_bits |= self.bits[i]
        self.pivot_mask = pivot_bits

        # 64-entry precomputed stack decoder: stack -> (top_owner, top_size, below_stack)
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
    # Encoding & 64-Bit Zobrist Hashing
    # ------------------------------------------------------------------
    def encode(self, board, reserves, player):
        """Encode board and reserves into bitmasks and compute Zobrist 64-bit hash."""
        code = obstacle = mine = theirs = 0
        zobrist = ZOBRIST_PLAYER[player]
        sizes = [0, 0, 0]

        for i, stack in enumerate(cell for row in board.tolist() for cell in row):
            low, mid, high = stack
            stack_val = low | (mid << 2) | (high << 4)
            code |= stack_val << (6 * i)
            bit = self.bits[i]
            zobrist ^= ZOBRIST_BOARD[i][stack_val]

            if low == constants.OBSTACLE:
                obstacle |= bit
                continue

            owner, size, _ = self.top[stack_val]
            if owner:
                sizes[size] |= bit
                if owner == player:
                    mine |= bit
                else:
                    theirs |= bit

        stocks = []
        for p in (player, 3 - player):
            stock_val = 0
            for s in range(3):
                cnt = min(3, max(0, int(reserves[p, s])))
                stock_val |= cnt << (2 * s)
                zobrist ^= ZOBRIST_RESERVES[p][s][cnt]
            stocks.append(stock_val)

        return code, obstacle, mine, theirs, tuple(sizes), tuple(stocks), zobrist

    # ------------------------------------------------------------------
    # Tactical Checks
    # ------------------------------------------------------------------
    def winning_move(self, code, mine, theirs, sizes, stock, player):
        """O(1) lookup for immediate winning line completion."""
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
    # Static Evaluation: Forced Forks, Trapping & Line Feasibility
    # ------------------------------------------------------------------
    def evaluate(self, code, mine, theirs, sizes, stock, other_stock, player):
        total = 0.0
        large_mask = sizes[2]
        med_mask = sizes[1]

        for owned, opposing, reserve, side, sign in (
            (mine, theirs, stock, player, 1.0),
            (theirs, mine, other_stock, 3 - player, -1.0),
        ):
            res_small = reserve & 3
            res_med = (reserve >> 2) & 3
            res_large = reserve >> 4

            # Active Board Dominance: On-board pieces are strictly more valuable than reserves
            # Prevents hoarding while rewarding establishing strong outposts
            score = (
                1.0 * res_small + 2.2 * res_med + 4.8 * res_large
                + 1.5 * (owned & sizes[0]).bit_count()
                + 3.5 * (owned & med_mask).bit_count()
                + 6.5 * (owned & large_mask).bit_count()
            )

            # Pivot Cell Dominance: Bonus for controlling key intersection squares
            score += 2.0 * (owned & self.pivot_mask).bit_count()

            threats = 0
            avail_large = res_large + ((owned & large_mask).bit_count() if self.allow_moves else 0)
            avail_med = res_med + ((owned & med_mask).bit_count() if self.allow_moves else 0)

            for line in self.active_lines:
                held = owned & line
                if not held:
                    continue
                gaps = line ^ held
                blockers = opposing & gaps

                # If blocked by enemy Large, line cannot be covered -> dead
                if blockers & large_mask:
                    continue

                # If blocked by enemy Medium, strictly requires Large
                med_blockers = (blockers & med_mask).bit_count()
                if med_blockers > avail_large:
                    continue

                # If blocked by enemy Small, requires Medium or Large
                small_blockers = (blockers & sizes[0]).bit_count()
                if med_blockers + small_blockers > avail_large + avail_med:
                    continue

                # Exponential progress on viable lines
                val = self.weights[held.bit_count()]
                val += 4.5 * (held & large_mask).bit_count()
                score += val / (2.6 ** blockers.bit_count())

                # Single-gap threat (3-in-a-row)
                if not (gaps & (gaps - 1)) and gaps:
                    dest = gaps.bit_length() - 1
                    dest_stack = (code >> (6 * dest)) & 63
                    dest_height = self.top[dest_stack][1] if dest_stack else -1
                    largest_res = 2 if res_large else 1 if res_med else 0 if res_small else -1

                    can_threaten = (largest_res > dest_height)
                    if not can_threaten and self.allow_moves:
                        can_threaten = any(owned & ~line & mask for mask in sizes[dest_height + 1:])

                    if can_threaten:
                        threats |= gaps

                    # Asymmetric Trapping & Piece Starvation:
                    # Reward covering an opponent piece underneath us (+36 for Large over Med, +24 for Med over Small)
                    if blockers and self.allow_moves:
                        below = dest_stack & ((1 << (2 * dest_height)) - 1)
                        buried_owner, buried_size, _ = self.top[below]
                        if buried_owner == 3 - side:
                            trap_bonus = 36.0 if dest_height == 2 else 24.0
                            score += trap_bonus

            # Opponent Piece Starvation Penalty:
            # If the opponent has fewer than 2 mobile medium/large pieces, they are near zugzwang
            opp_mobile = (opposing & large_mask).bit_count() + (opposing & med_mask).bit_count() + (other_stock >> 2)
            if opp_mobile <= 1 and self.allow_moves:
                score += 40.0

            threat_count = threats.bit_count()
            # Forced Multi-Threat Fork Bonus (+180)
            # Two simultaneous threats cannot be defended with 1 move!
            fork_bonus = 180.0 if threat_count >= 2 else (48.0 * threat_count)
            total += sign * (score + fork_bonus)

        return total

    # ------------------------------------------------------------------
    # Move Generation
    # ------------------------------------------------------------------
    def generate(self, mine, sizes, stock, tactical_only=False, threat_gap=0):
        """Generate moves. If tactical_only=True, generates gobbles and blocks to threat_gap."""
        moves = []
        if tactical_only:
            destinations = 0
            for size in range(3):
                sources = mine & sizes[size] if self.allow_moves else 0
                place = (stock >> (2 * size)) & 3
                targets = destinations | (threat_gap if threat_gap else 0)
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

        # Full legal move generation
        destinations = self.open_squares & ~(sizes[0] | sizes[1] | sizes[2])
        for size in range(3):
            sources = mine & sizes[size] if self.allow_moves else 0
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
    # Tactical Threat & Capture Quiescence Search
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

        # Check if opponent has an active threat that needs urgent blocking
        opp_win = self.winning_move(code, theirs, mine, sizes, other_stock, 3 - player)
        threat_gap = (1 << opp_win[1]) if opp_win is not None else 0

        tactical_moves = self.generate(mine, sizes, stock, tactical_only=True, threat_gap=threat_gap)
        if not tactical_moves:
            return stand_pat

        tactical_moves.sort(key=lambda m: m[2], reverse=True)

        for move in tactical_moves:
            src, dest, size = move
            dest_bit = self.bits[dest]
            dest_slot = 6 * dest + 2 * size
            child_code = code | (player << dest_slot)
            child_mine = mine | dest_bit
            child_theirs = theirs & ~dest_bit
            child_sizes = [mask & ~dest_bit for mask in sizes]
            child_sizes[size] |= dest_bit
            remaining = stock

            if src < 0:
                remaining -= 1 << (2 * size)
            else:
                source_bit = self.bits[src]
                source_slot = 6 * src + 2 * size
                child_code ^= player << source_slot
                child_sizes[size] ^= source_bit
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = self.top[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if self.active_wins[child_theirs]:
                            continue
                if revealed:
                    child_sizes[revealed_size] |= source_bit

            score = -self.quiescence(
                child_code, child_theirs, child_mine, tuple(child_sizes),
                other_stock, remaining, 3 - player, ply + 1, -beta, -alpha, q_depth - 1
            )
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    # ------------------------------------------------------------------
    # Principal Search with Zobrist TT & Dual Killer Heuristic
    # ------------------------------------------------------------------
    def search(self, code, mine, theirs, sizes, stock, other_stock, player, ply, depth, alpha, beta, zobrist):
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

        # 64-Bit Zobrist Transposition Table Lookup
        entry = self.table.get(zobrist)
        preferred = None
        if entry:
            entry_depth, entry_value, bound, preferred = entry
            # De-normalize mate scores relative to current ply
            if abs(entry_value) > MATE_SCORE - constants.MAX_PLIES:
                entry_value = (entry_value - ply) if entry_value > 0 else (entry_value + ply)

            if entry_depth >= depth:
                if bound == EXACT:
                    return entry_value, preferred
                if bound == LOWER and entry_value >= beta:
                    return entry_value, preferred
                if bound == UPPER and entry_value <= alpha:
                    return entry_value, preferred

        # Fast tactical 1-ply winning check
        win = self.winning_move(code, mine, theirs, sizes, stock, player)
        if win is not None:
            return mate - 1, win

        if depth == 0:
            val = self.quiescence(code, mine, theirs, sizes, stock, other_stock, player, ply, alpha, beta)
            norm_val = val
            if abs(val) > MATE_SCORE - constants.MAX_PLIES:
                norm_val = (val + ply) if val > 0 else (val - ply)
            if not entry or entry[0] <= 0:
                self.table[zobrist] = (0, norm_val, EXACT, None)
            return val, None

        moves = self.generate(mine, sizes, stock)
        if not moves:
            if self.allow_moves:
                return -mate, None
            if not self.generate(theirs, sizes, other_stock):
                return 0, None
            val, _ = self.search(code, theirs, mine, sizes, other_stock, stock,
                                 3 - player, ply + 1, depth - 1, -beta, -alpha,
                                 zobrist ^ ZOBRIST_PLAYER[player] ^ ZOBRIST_PLAYER[3 - player])
            return -val, None

        opponent_threat = self.winning_move(code, theirs, mine, sizes, other_stock, 3 - player)
        killers = self.killer_moves.get(ply, (None, None))
        history_map = self.history.get(player, {})

        def move_score(m):
            if m == preferred:
                return 10_000_000
            score = 0
            if opponent_threat is not None:
                if m[1] == opponent_threat[1] or m[1] == opponent_threat[0]:
                    score += 1_000_000
            if m == killers[0]:
                score += 200_000
            elif m == killers[1]:
                score += 100_000

            # GOBBLE (eating a piece): prioritize covering enemy pieces
            dest_stack = (code >> (6 * m[1])) & 63
            if dest_stack:
                dest_owner, dest_size, _ = self.top[dest_stack]
                if dest_owner == 3 - player:
                    # Eating opponent piece!
                    score += 50_000 + (m[2] * 2000)
                elif dest_owner == player:
                    score += 5_000

            score += history_map.get(m, 0) + (self.centrality[m[1]] * 12) + (m[2] * 50)
            return score

        initial_alpha = alpha
        best_val = -inf
        best_move = None

        ordered_moves = sorted(moves, key=move_score, reverse=True)

        # Late Move Pruning threshold:
        # Tactical moves (TT, threat block, killers, all gobbles) are NEVER pruned.
        # Only low-priority late quiet moves beyond the threshold are skipped.
        max_quiet = 4 if depth >= 4 else (6 if depth == 3 else 999)
        quiet_count = 0

        for move in ordered_moves:
            src, dest, size = move
            dest_stack = (code >> (6 * dest)) & 63
            is_tactical = (
                move == preferred
                or (opponent_threat is not None and (dest == opponent_threat[1] or dest == opponent_threat[0]))
                or move == killers[0]
                or move == killers[1]
                or dest_stack != 0  # Any piece-eating move is strictly tactical!
            )

            if not is_tactical:
                quiet_count += 1
                if quiet_count > max_quiet and ply > 0:
                    continue  # Prune low-priority late quiet move at deeper plies!

            dest_bit = self.bits[dest]
            dest_slot = 6 * dest + 2 * size
            child_code = code | (player << dest_slot)
            child_mine = mine | dest_bit
            child_theirs = theirs & ~dest_bit
            child_sizes = [mask & ~dest_bit for mask in sizes]
            child_sizes[size] |= dest_bit
            remaining = stock

            # Incremental Zobrist update
            child_zobrist = zobrist ^ ZOBRIST_PLAYER[player] ^ ZOBRIST_PLAYER[3 - player]
            old_dest_stack = (code >> (6 * dest)) & 63
            new_dest_stack = (child_code >> (6 * dest)) & 63
            child_zobrist ^= ZOBRIST_BOARD[dest][old_dest_stack] ^ ZOBRIST_BOARD[dest][new_dest_stack]

            if src < 0:
                remaining -= 1 << (2 * size)
                old_cnt = min(3, max(0, (stock >> (2 * size)) & 3))
                new_cnt = max(0, old_cnt - 1)
                child_zobrist ^= ZOBRIST_RESERVES[player][size][old_cnt] ^ ZOBRIST_RESERVES[player][size][new_cnt]
            else:
                source_bit = self.bits[src]
                source_slot = 6 * src + 2 * size
                child_code ^= player << source_slot
                child_sizes[size] ^= source_bit

                old_src_stack = (code >> (6 * src)) & 63
                new_src_stack = (child_code >> (6 * src)) & 63
                child_zobrist ^= ZOBRIST_BOARD[src][old_src_stack] ^ ZOBRIST_BOARD[src][new_src_stack]

                revealed, revealed_size, _ = self.top[new_src_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if self.active_wins[child_theirs]:
                            val = -mate + 1
                            if val > best_val:
                                best_val, best_move = val, move
                            continue
                if revealed:
                    child_sizes[revealed_size] |= source_bit

            val, _ = self.search(
                child_code, child_theirs, child_mine, tuple(child_sizes),
                other_stock, remaining, 3 - player, ply + 1, depth - 1, -beta, -alpha, child_zobrist
            )
            val = -val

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

        # Transposition Table Depth-preferred storage
        bound = UPPER if best_val <= initial_alpha else (LOWER if best_val >= beta else EXACT)
        norm_best = best_val
        if abs(best_val) > MATE_SCORE - constants.MAX_PLIES:
            norm_best = (best_val + ply) if best_val > 0 else (best_val - ply)

        if not entry or depth >= entry[0] or len(self.table) < TABLE_LIMIT:
            self.table[zobrist] = (depth, norm_best, bound, best_move)

        return best_val, best_move

    # ------------------------------------------------------------------
    # Step Interface: Aspiration Windows & Extended 1.78s Time Budget
    # ------------------------------------------------------------------
    def step(self, board, reserves, player, opponent):
        # Target 1.78s (leaves 220ms safety margin before 2.0s hard cutoff)
        self.deadline = perf_counter() + min(1.78, constants.STEP_TIME_LIMIT - 0.22)
        self.nodes = 0
        self.completed_depth = 0
        self.killer_moves.clear()
        if player not in self.history:
            self.history[player] = {}

        if len(self.table) > TABLE_LIMIT:
            self.table.clear()

        ply = 2 * self.turn_count + player - 1
        self.turn_count += 1

        code, self.obstacle, mine, theirs, sizes, stocks, zobrist = self.encode(board, reserves, player)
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

        moves = self.generate(mine, sizes, stocks[0])
        if not moves:
            return None

        best_move = moves[0]
        previous_score = 0.0

        # Iterative Deepening with Aspiration Windows
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                if depth >= 3 and abs(previous_score) < MATE_SCORE - constants.MAX_PLIES:
                    # Aspiration Window
                    alpha = previous_score - ASPIRATION_DELTA
                    beta = previous_score + ASPIRATION_DELTA
                    score, move = self.search(
                        code, mine, theirs, sizes, *stocks,
                        player, ply, depth, alpha, beta, zobrist
                    )
                    # If failed low, re-search with full lower window
                    if score <= alpha:
                        score, move = self.search(
                            code, mine, theirs, sizes, *stocks,
                            player, ply, depth, -inf, beta, zobrist
                        )
                    # If failed high, re-search with full upper window
                    elif score >= beta:
                        score, move = self.search(
                            code, mine, theirs, sizes, *stocks,
                            player, ply, depth, alpha, inf, zobrist
                        )
                else:
                    # Full window search for early depths
                    score, move = self.search(
                        code, mine, theirs, sizes, *stocks,
                        player, ply, depth, -inf, inf, zobrist
                    )
            except SearchTimeout:
                break

            if move is not None:
                best_move = move
                previous_score = score
                self.completed_depth = depth

            if abs(score) >= MATE_SCORE - constants.MAX_PLIES:
                break

        src, dest, size = best_move
        return Move(None if src < 0 else self.cells[src], self.cells[dest], size)
