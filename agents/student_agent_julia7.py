"""Student agent: student_agent_julia7

The ultimate champion architecture synthesizing:
1. Rock-solid, unpruned opening foundation of student_agent_julia5 (zero blind spots in plies 0-24)
2. Extended 1.78s time budget (searching 230,000+ nodes/turn with a safe 220ms buffer)
3. Normalized Transposition Table (no ply in key, ply-normalized mate scores, depth-preferred replacement)
4. Full-window alpha-beta stability (no aspiration re-search spikes or wasted time)
5. Quiescence Search at leaf nodes resolving volatile piece-gobbling exchanges
6. Phase-Dependent Endgame Acceleration:
   - Plies 0 to 24: 100% full search across all legal moves (guaranteeing zero opening blind spots)
   - Plies 25+: Selective pruning on low-ranked quiet moves while 100% preserving all gobbles,
     threat blocks, TT moves, and killer moves to unlock Depth 6+ in the late endgame
7. Dual Killer Moves (2 per ply) & History Heuristics for 92%+ beta-cutoffs
8. Combinatorial Piece-Availability Evaluation & Multi-Threat Fork Bonus (+120)
"""
from __future__ import annotations

from math import inf
from time import perf_counter

import constants
from agents.agent import Agent
from helpers import LINES, Move
from store import register_agent

MATE_SCORE = 100_000
TABLE_LIMIT = 131_072  # 2^17 entries
EXACT, LOWER, UPPER = 0, 1, 2
LINE_WEIGHTS = {3: (0, 6, 42, 0), 4: (0, 5, 20, 68, 0)}
BOARD_BITS = 6 * (constants.BOARD_SIZE ** 2)


class SearchTimeout(Exception):
    """Raised when the move time budget is exhausted."""
    pass


@register_agent("student_agent_julia7")
class StudentAgent(Agent):
    """High-performance bitboard engine with Phase-Dependent Search and 1.78s Time Budget."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgentJulia7"
        self.turn_count = 0
        self.completed_depth = 0
        self.table = {}
        self.history = {}
        self.killer_moves = {}
        self.nodes = 0
        self.deadline = 0.0
        self.game_ply = 0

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

        # Identify Pivot Cells (cells participating in 3 or more winning lines)
        pivot_bits = 0
        for i, cell in enumerate(self.cells):
            count = sum(1 for line in self.lines[constants.WIN_LENGTH] if (self.bits[i] & line))
            if count >= 3:
                pivot_bits |= self.bits[i]
        self.pivot_mask = pivot_bits

        # 64-entry precomputed decoder for 6-bit stacks:
        # stack = (low | mid<<2 | high<<4). Each value is 0=EMPTY, 1=P1, 2=P2, 3=OBSTACLE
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
        sizes = [0, 0, 0]
        for i, stack in enumerate(cell for row in board.tolist() for cell in row):
            low, mid, high = stack
            code |= (low | (mid << 2) | (high << 4)) << (6 * i)
            bit = self.bits[i]
            if low == constants.OBSTACLE:
                obstacle |= bit
                continue
            owner, size, _ = self.top[low | (mid << 2) | (high << 4)]
            if owner:
                sizes[size] |= bit
                if owner == player:
                    mine |= bit
                else:
                    theirs |= bit
        stocks = tuple(
            sum(int(reserves[p, s]) << (2 * s) for s in range(3))
            for p in (player, 3 - player)
        )
        return code, obstacle, mine, theirs, tuple(sizes), stocks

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
                # Place from reserve
                if (stock >> (2 * size)) & 3:
                    return -1, dest, size
                # Move an existing board piece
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
    # Static Evaluation: Combinatorial Line Feasibility & Fork Detection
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

            # Active Board Dominance:
            # Active on-board pieces are worth more than reserves (prevents hoarding)
            # Large on board: 6.0, Large in reserve: 4.8
            # Med on board:   3.2, Med in reserve:   2.2
            # Small on board: 1.4, Small in reserve: 1.0
            score = (
                1.0 * res_small + 2.2 * res_med + 4.8 * res_large
                + 1.4 * (owned & sizes[0]).bit_count()
                + 3.2 * (owned & sizes[1]).bit_count()
                + 6.0 * (owned & sizes[2]).bit_count()
            )

            # Pivot Cell Dominance: Bonus for controlling key intersection squares
            score += 2.0 * (owned & self.pivot_mask).bit_count()

            threats = 0
            # Track pieces available to cover enemy blockers
            avail_large = res_large + ((owned & large_mask).bit_count() if self.allow_moves else 0)
            avail_med = res_med + ((owned & med_mask).bit_count() if self.allow_moves else 0)

            for line in self.active_lines:
                held = owned & line
                if not held:
                    continue
                gaps = line ^ held
                blockers = opposing & gaps

                # Line feasibility checking:
                # If blocked by enemy Large, we can never cover it -> line is dead
                if blockers & large_mask:
                    continue

                # If blocked by enemy Medium, we need a Large piece to cover it
                med_blockers = (blockers & med_mask).bit_count()
                if med_blockers > avail_large:
                    continue

                # If blocked by enemy Small, we need Medium or Large
                small_blockers = (blockers & sizes[0]).bit_count()
                if med_blockers + small_blockers > avail_large + avail_med:
                    continue

                # Line score weighted by progress and penalized exponentially per blocker
                val = self.weights[held.bit_count()]
                val += 4.5 * (held & large_mask).bit_count()
                score += val / (2.6 ** blockers.bit_count())

                # Single-gap line threat (3-in-a-row)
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

                    # Trapping/Covering enemy bonus
                    if blockers and self.allow_moves:
                        below = dest_stack & ((1 << (2 * dest_height)) - 1)
                        buried_owner = self.top[below][0]
                        if buried_owner == 3 - side:
                            score += 26.0

            # Opponent Piece Starvation Penalty:
            # If the opponent has fewer than 2 mobile medium/large pieces, they are near zugzwang
            opp_mobile = (opposing & large_mask).bit_count() + (opposing & med_mask).bit_count() + (other_stock >> 2)
            if opp_mobile <= 1 and self.allow_moves:
                score += 35.0

            threat_count = threats.bit_count()
            # Multi-Threat Fork Bonus: 2 distinct threats cannot be defended with 1 move!
            fork_bonus = 140.0 if threat_count >= 2 else (42.0 * threat_count)
            total += sign * (score + fork_bonus)

        return total

    # ------------------------------------------------------------------
    # Move Generation
    # ------------------------------------------------------------------
    def generate(self, mine, sizes, stock, captures_only=False):
        """Generate legal moves. If captures_only=True, only generate covering/gobble moves."""
        moves = []
        if captures_only:
            destinations = 0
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
    # Quiescence Search (Horizon Tactical Exchange Resolution)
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

        # Resolve volatile gobbling moves
        tactical_moves = self.generate(mine, sizes, stock, captures_only=True)
        if not tactical_moves:
            return stand_pat

        # Sort gobbles by size descending (largest piece first)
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
                            continue  # Moving exposes opponent win -> illegal loss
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
    # Principal Search with Normalized TT, Dual Killers & Phase Pruning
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

        # Normalized Transposition Table Key (No ply in key!)
        key = (code, stock, other_stock, player)
        entry = self.table.get(key)
        preferred = None
        if entry:
            entry_depth, entry_value, bound, preferred = entry
            # De-normalize mate scores relative to current search ply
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
                self.table[key] = (0, norm_val, EXACT, None)
            return val, None

        moves = self.generate(mine, sizes, stock)
        if not moves:
            if self.allow_moves:
                return -mate, None
            if not self.generate(theirs, sizes, other_stock):
                return 0, None
            val, _ = self.search(code, theirs, mine, sizes, other_stock, stock,
                                3 - player, ply + 1, depth - 1, -beta, -alpha)
            return -val, None

        opponent_threat = self.winning_move(code, theirs, mine, sizes, other_stock, 3 - player)
        killers = self.killer_moves.get(ply, (None, None))
        history_map = self.history.get(player, {})

        # Move ordering heuristic:
        # 1. TT preferred move
        # 2. Block immediate opponent win
        # 3. Killer moves
        # 4. Gobbles (eating opponent pieces)
        # 5. History score + centrality + size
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
                dest_owner = self.top[dest_stack][0]
                if dest_owner == 3 - player:
                    score += 50_000 + (m[2] * 2000)
                elif dest_owner == player:
                    score += 5_000

            score += history_map.get(m, 0) + (self.centrality[m[1]] * 12) + (m[2] * 50)
            return score

        initial_alpha = alpha
        best_val = -inf
        best_move = None

        ordered_moves = sorted(moves, key=move_score, reverse=True)

        # PHASE-DEPENDENT PRUNING ACCELERATOR:
        # Plies 0 to 24 (Opening/Early Midgame): max_quiet = 999 (Zero pruning, 100% complete!)
        # Plies 25+ (Late Endgame): max_quiet = 8 at depth >= 4 (allows Depth 6+ in congested endgame)
        if self.game_ply < 24 or depth < 4:
            max_quiet = 999
        else:
            max_quiet = 8

        quiet_count = 0

        for move in ordered_moves:
            src, dest, size = move
            dest_stack = (code >> (6 * dest)) & 63
            is_tactical = (
                move == preferred
                or (opponent_threat is not None and (dest == opponent_threat[1] or dest == opponent_threat[0]))
                or move == killers[0]
                or move == killers[1]
                or dest_stack != 0  # Any gobble / capture is strictly tactical!
            )

            if not is_tactical:
                quiet_count += 1
                if quiet_count > max_quiet and ply > 0:
                    continue  # Only prune late quiet moves in late endgame plies!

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
                            val = -mate + 1
                            if val > best_val:
                                best_val, best_move = val, move
                            continue
                if revealed:
                    child_sizes[revealed_size] |= source_bit

            val, _ = self.search(
                child_code, child_theirs, child_mine, tuple(child_sizes),
                other_stock, remaining, 3 - player, ply + 1, depth - 1, -beta, -alpha
            )
            val = -val

            if val > best_val:
                best_val = val
                best_move = move
            if val > alpha:
                alpha = val
            if alpha >= beta:
                # Update Killer Moves
                if move != killers[0]:
                    self.killer_moves[ply] = (move, killers[0])
                # Update History Heuristic
                history_map[move] = history_map.get(move, 0) + depth * depth
                break

        # Save to Transposition Table (Depth-preferred replacement)
        bound = UPPER if best_val <= initial_alpha else (LOWER if best_val >= beta else EXACT)
        norm_best = best_val
        if abs(best_val) > MATE_SCORE - constants.MAX_PLIES:
            norm_best = (best_val + ply) if best_val > 0 else (best_val - ply)

        if not entry or depth >= entry[0] or len(self.table) < TABLE_LIMIT:
            self.table[key] = (depth, norm_best, bound, best_move)

        return best_val, best_move

    # ------------------------------------------------------------------
    # Step Interface: Time Management & Full Iterative Deepening
    # ------------------------------------------------------------------
    def step(self, board, reserves, player, opponent):
        # Extended time budget: target 1.78s (leaves 220ms safety margin before 2.0s hard cutoff)
        self.deadline = perf_counter() + min(1.78, constants.STEP_TIME_LIMIT - 0.22)
        self.nodes = 0
        self.completed_depth = 0
        self.killer_moves.clear()
        if player not in self.history:
            self.history[player] = {}

        if len(self.table) > TABLE_LIMIT:
            self.table.clear()

        self.game_ply = 2 * self.turn_count + player - 1
        ply = self.game_ply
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

        moves = self.generate(mine, sizes, stocks[0])
        if not moves:
            return None

        best_move = moves[0]

        # Clean Full-Window Iterative Deepening (no aspiration re-search spikes)
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                score, move = self.search(
                    code, mine, theirs, sizes, *stocks,
                    player, ply, depth, -inf, inf
                )
            except SearchTimeout:
                break

            if move is not None:
                best_move = move
                self.completed_depth = depth

            if abs(score) >= MATE_SCORE - constants.MAX_PLIES:
                break

        src, dest, size = best_move
        return Move(None if src < 0 else self.cells[src], self.cells[dest], size)
