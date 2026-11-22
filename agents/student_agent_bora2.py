"""Student agent: edit ONLY this file."""
from math import inf
from time import perf_counter

from agents.agent import Agent
from helpers import (
    get_valid_moves,
    state_key,
    LINES,
)
from store import register_agent
import constants

WIN_SCORE = 100000
TABLE_LIMIT = 32768
EXACT, LOWER, UPPER = range(3)


LINE_WEIGHTS = {3: (0, 4, 36, 0), 4: (0, 4, 16, 56, 0)}


def visible_masks(board, cells):
    """Collect visible owners and sizes into one bit per board square."""
    owners = [0] * (constants.OBSTACLE + 1)
    sizes = [0] * constants.NUM_SIZES
    heights = [-1] * len(cells)
    stacks = board.tolist()
    for i, (r, c) in enumerate(cells):
        small, medium, large = stacks[r][c]
        bit = 1 << i
        if small == constants.OBSTACLE:
            owners[constants.OBSTACLE] |= bit
        elif large:
            owners[large] |= bit
            sizes[constants.LARGE] |= bit
            heights[i] = constants.LARGE
        elif medium:
            owners[medium] |= bit
            sizes[constants.MEDIUM] |= bit
            heights[i] = constants.MEDIUM
        elif small:
            owners[small] |= bit
            sizes[constants.SMALL] |= bit
            heights[i] = constants.SMALL
        else:
            owners[constants.EMPTY] |= bit
    return owners, sizes, heights, stacks


class SearchTimeout(Exception):
    pass


@register_agent("student_agent_bora2")
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()
        self.turn_count = 0
        self.completed_depth = 0
        self.table = {}
        self.cells = tuple(
            (r, c) for r in range(constants.BOARD_SIZE)
            for c in range(constants.BOARD_SIZE)
        )
        self.cell_bits = {cell: 1 << i for i, cell in enumerate(self.cells)}
        self.line_masks = {
            length: tuple(sum(self.cell_bits[cell] for cell in line) for line in lines)
            for length, lines in LINES.items()
        }

    def evaluate(self, board, reserves, player, opponent, visible=None):
        """Score lines, threats, and reserves from player's perspective."""
        if visible is None:
            visible = visible_masks(board, self.cells)
        owners, sizes, heights, stacks = visible
        stock = reserves.tolist()
        length = constants.WIN_LENGTH
        weights = LINE_WEIGHTS[length]
        allow_moves = constants.ALLOW_MOVES

        scores = {}
        for side, other in ((player, opponent), (opponent, player)):
            small, medium, large = stock[side]
            score = small + 2 * medium + 4 * large
            largest_reserve = 2 if large else 1 if medium else 0 if small else -1
            mine = owners[side]
            theirs = owners[other]
            threats = 0

            for line in self.line_masks[length]:
                controlled = line & mine
                if not controlled or line & owners[constants.OBSTACLE]:
                    continue
                gaps = line ^ controlled
                blockers = gaps & theirs
                if not blockers & sizes[constants.LARGE]:
                    line_score = weights[controlled.bit_count()]
                    line_score += 3 * (controlled & sizes[constants.LARGE]).bit_count()
                    score += line_score / (3 ** blockers.bit_count())

                if not gaps or gaps & (gaps - 1):
                    continue
                index = gaps.bit_length() - 1
                height = heights[index]
                if largest_reserve > height or (
                    allow_moves and any(mine & ~line & mask for mask in sizes[height + 1:])
                ):
                    threats |= gaps

                # Lifting an opposing piece may uncover this side's win.
                if blockers and allow_moves:
                    r, c = self.cells[index]
                    for hidden in reversed(stacks[r][c][:height]):
                        if hidden:
                            if hidden == side:
                                score += 20
                            break

            count = threats.bit_count()
            scores[side] = score + 32 * count + (80 if count >= 2 else 0)

        return scores[player] - scores[opponent]

    def ordered_moves(self, moves, visible, reserves, player, preferred):
        """Order wins and blocks ahead of ordinary moves."""
        owners, sizes, heights, _ = visible
        opponent = 3 - player
        winning = {}
        blocking = {}
        opponent_stock = reserves[opponent].tolist()

        for line in self.line_masks[constants.WIN_LENGTH]:
            if line & owners[constants.OBSTACLE]:
                continue
            gap = line & ~owners[player]
            if gap and not gap & (gap - 1):
                # A source in every line sharing this gap would break them all.
                winning[gap] = winning.get(gap, line) & line

            gap = line & ~owners[opponent]
            if gap and not gap & (gap - 1):
                height = heights[gap.bit_length() - 1]
                for size in range(constants.LARGE, height, -1):
                    if opponent_stock[size] or (
                        constants.ALLOW_MOVES and owners[opponent] & sizes[size] & ~line
                    ):
                        blocking[gap] = max(size, blocking.get(gap, -1))
                        break

        def priority(move):
            r, c = move.dest
            gap = self.cell_bits[move.dest]
            if gap in winning and not self.cell_bits.get(move.src, 0) & winning[gap]:
                tactical = 3
            elif move == preferred:
                tactical = 2
            elif move.size >= blocking.get(gap, constants.NUM_SIZES):
                tactical = 1
            else:
                tactical = 0
            centrality = min(r, constants.BOARD_SIZE - 1 - r) + min(
                c, constants.BOARD_SIZE - 1 - c
            )
            return tactical, centrality, move.size

        return sorted(moves, key=priority, reverse=True)

    def search(self, board, reserves, player, last_mover, ply, depth, alpha, beta):
        """Fail-soft negamax with alpha-beta pruning and a bounded position cache."""
        if perf_counter() >= self.deadline:
            raise SearchTimeout

        # Include ply for the draw limit and last mover for simultaneous lines after a pass.
        key = state_key(board, reserves, player) + bytes((ply, last_mover))
        alpha_start, beta_start = alpha, beta
        entry = self.table.get(key)
        preferred = None
        if entry is not None:
            cached_depth, value, bound, preferred = entry
            if cached_depth >= depth and (
                bound == EXACT or (bound == LOWER and value >= beta)
                or (bound == UPPER and value <= alpha)
            ):
                return value, preferred

        visible = visible_masks(board, self.cells)
        owners, sizes, _, _ = visible
        mate = WIN_SCORE - ply
        lines = self.line_masks[constants.WIN_LENGTH]
        for side in (3 - last_mover, last_mover):
            occupied = owners[side]
            if any(line & occupied == line for line in lines):
                return (mate if side == player else -mate), None
        if ply >= constants.MAX_PLIES:
            return 0, None

        if depth == 0:
            smallest = -1 if owners[constants.EMPTY] else next(
                size for size, mask in enumerate(sizes) if mask
            )
            if constants.ALLOW_MOVES:
                can_place = reserves[player, smallest + 1:].any()
                can_move = any(owners[player] & mask for mask in sizes[smallest + 1:])
                if not can_place and not can_move:
                    return -mate, None
            elif not reserves[1:, smallest + 1:].any():
                return 0, None
            value = self.evaluate(board, reserves, player, 3 - player, visible)
            self.remember(key, depth, value, EXACT, None)
            return value, None

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            if constants.ALLOW_MOVES:
                return -mate, None
            if not get_valid_moves(board, reserves, 3 - player):
                return 0, None
            value, _ = self.search(
                board, reserves, 3 - player, last_mover, ply + 1, depth - 1, -beta, -alpha
            )
            return -value, None

        best, best_move = -inf, None
        for move in self.ordered_moves(moves, visible, reserves, player, preferred):
            # Moves generated above are legal, so the destination slot is empty.
            r, c = move.dest
            size = move.size
            if move.src is None:
                reserves[player, size] -= 1
            else:
                sr, sc = move.src
                board[sr, sc, size] = constants.EMPTY
            board[r, c, size] = player
            try:
                reply, _ = self.search(
                    board, reserves, 3 - player, player, ply + 1, depth - 1, -beta, -alpha
                )
            finally:
                board[r, c, size] = constants.EMPTY
                if move.src is None:
                    reserves[player, size] += 1
                else:
                    board[sr, sc, size] = player

            value = -reply
            if value > best:
                best, best_move = value, move
            alpha = max(alpha, best)
            if alpha >= beta or best >= mate - 1:
                break

        bound = UPPER if best <= alpha_start else LOWER if best >= beta_start else EXACT
        self.remember(key, depth, best, bound, best_move)
        return best, best_move

    def remember(self, key, depth, value, bound, move):
        entry = self.table.get(key)
        if entry is None and len(self.table) >= TABLE_LIMIT:
            return
        if entry is None or depth > entry[0] or (depth == entry[0] and entry[2] != EXACT):
            self.table[key] = (depth, value, bound, move)

    def step(self, board, reserves, player, opponent):
        self.deadline = perf_counter() + constants.STEP_TIME_LIMIT - 0.12
        self.completed_depth = 0
        self.table.clear()

        ply = 2 * self.turn_count + player - 1
        self.turn_count += 1

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None

        best_move = moves[0]
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                value, move = self.search(
                    board, reserves, player, opponent, ply, depth, -inf, inf
                )
            except SearchTimeout:
                break
            if move is None:
                break
            best_move = move
            self.completed_depth = depth
            if abs(value) >= WIN_SCORE - constants.MAX_PLIES:
                break

        return best_move
