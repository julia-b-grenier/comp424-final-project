"""Bora3: deadline-limited alpha-beta on compact board masks."""
from math import inf
from time import perf_counter

import constants
from agents.agent import Agent
from helpers import LINES, Move
from store import register_agent

WIN = 100000
TABLE_LIMIT = 65536
EXACT, LOWER, UPPER = range(3)
LINE_WEIGHTS = {3: (0, 4, 36, 0), 4: (0, 4, 16, 56, 0)}
BOARD_BITS = 6 * constants.BOARD_SIZE ** 2


class SearchTimeout(Exception):
    pass


@register_agent("student_agent_bora3")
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
        self.bits = tuple(1 << i for i in range(len(self.cells)))
        self.full = (1 << len(self.cells)) - 1
        self.centrality = tuple(
            min(r, constants.BOARD_SIZE - 1 - r)
            + min(c, constants.BOARD_SIZE - 1 - c)
            for r, c in self.cells
        )
        indexes = {cell: i for i, cell in enumerate(self.cells)}
        self.lines = {
            length: tuple(sum(self.bits[indexes[cell]] for cell in line) for line in lines)
            for length, lines in LINES.items()
        }
        self.top = tuple(
            next(((stack >> (2 * size)) & 3, size)
                 for size in (2, 1, 0)
                 if not size or (stack >> (2 * size)) & 3)
            for stack in range(64)
        )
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

    def encode(self, board, reserves, player):
        """Encode all stacks and reserves, plus masks for visible pieces."""
        code = obstacle = mine = theirs = small = medium = large = 0
        sizes = [small, medium, large]
        for i, stack in enumerate(cell for row in board.tolist() for cell in row):
            low, mid, high = stack
            code |= (low | mid << 2 | high << 4) << (6 * i)
            bit = self.bits[i]
            if low == constants.OBSTACLE:
                obstacle |= bit
                continue
            owner, size = self.top[low | mid << 2 | high << 4]
            if owner:
                sizes[size] |= bit
                if owner == player:
                    mine |= bit
                else:
                    theirs |= bit
        stocks = tuple(sum(int(reserves[p, s]) << (2 * s) for s in range(3))
                       for p in (player, 3 - player))
        return code, obstacle, mine, theirs, tuple(sizes), stocks

    def winning_move(self, code, mine, theirs, sizes, stock, player):
        """Find an immediate win, including safe moves from a stack."""
        for line, gap in self.active_near[mine]:
            if gap & self.obstacle:
                continue
            dest = gap.bit_length() - 1
            stack = (code >> (6 * dest)) & 63
            lowest = self.top[stack][1] + 1 if stack else 0
            for size in range(lowest, 3):
                if (stock >> (2 * size)) & 3:
                    return -1, dest, size
                sources = mine & sizes[size] if self.allow_moves else 0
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
        total = 0.0
        large_mask = sizes[2]
        for owned, opposing, reserve, side, sign in (
            (mine, theirs, stock, player, 1),
            (theirs, mine, other_stock, 3 - player, -1),
        ):
            small = reserve & 3
            medium = (reserve >> 2) & 3
            large = reserve >> 4
            largest = 2 if large else 1 if medium else 0 if small else -1
            score = small + 2 * medium + 5 * large
            threats = 0
            for line in self.active_lines:
                held = owned & line
                if not held:
                    continue
                gaps = line ^ held
                blockers = opposing & gaps
                if not blockers & large_mask:
                    value = self.weights[held.bit_count()]
                    value += 4 * (held & large_mask).bit_count()
                    score += value / (3 ** blockers.bit_count())
                if gaps & (gaps - 1) or not gaps:
                    continue
                dest = gaps.bit_length() - 1
                stack = (code >> (6 * dest)) & 63
                height = self.top[stack][1] if stack else -1
                if largest > height or (
                    self.allow_moves and any(owned & ~line & mask for mask in sizes[height + 1:])
                ):
                    threats |= gaps
                if blockers and self.allow_moves:
                    below = stack & ((1 << (2 * height)) - 1)
                    if self.top[below][0] == side:
                        score += 22
            count = threats.bit_count()
            total += sign * (score + 36 * count + (90 if count >= 2 else 0))
        return total

    def generate(self, mine, sizes, stock):
        moves = []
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

    def search(self, code, mine, theirs, sizes, stock, other_stock,
               player, ply, depth, alpha, beta):
        if perf_counter() >= self.deadline:
            raise SearchTimeout
        mate = WIN - ply
        # The preceding mover loses first if lifting a piece revealed our line.
        if self.active_wins[mine]:
            return mate, None
        if self.active_wins[theirs]:
            return -mate, None
        if ply >= constants.MAX_PLIES:
            return 0, None

        key = code | (stock << BOARD_BITS) | (other_stock << (BOARD_BITS + 6))
        key |= (ply << (BOARD_BITS + 12)) | ((player - 1) << (BOARD_BITS + 19))
        entry = self.table.get(key)
        preferred = None
        if entry:
            level, value, bound, preferred = entry
            if level >= depth and (
                bound == EXACT or (bound == LOWER and value >= beta)
                or (bound == UPPER and value <= alpha)
            ):
                return value, preferred

        win = self.winning_move(code, mine, theirs, sizes, stock, player)
        if win is not None:
            return mate - 1, win

        if depth == 0:
            if self.open_squares & ~(mine | theirs):
                smallest = 0
            elif sizes[0]:
                smallest = 1
            elif sizes[1]:
                smallest = 2
            else:
                smallest = 3
            if self.allow_moves:
                if not stock >> (2 * smallest) and not any(
                    mine & mask for mask in sizes[smallest:]
                ):
                    return -mate, None
            elif not (stock | other_stock) >> (2 * smallest):
                return 0, None
            value = self.evaluate(code, mine, theirs, sizes, stock, other_stock, player)
            if not entry and len(self.table) < TABLE_LIMIT:
                self.table[key] = (0, value, EXACT, None)
            return value, None

        moves = self.generate(mine, sizes, stock)
        if not moves:
            if self.allow_moves:
                return -mate, None
            if not self.generate(theirs, sizes, other_stock):
                return 0, None
            value, _ = self.search(code, theirs, mine, sizes, other_stock, stock,
                                   3 - player, ply + 1, depth - 1, -beta, -alpha)
            return -value, None

        threat = self.winning_move(code, theirs, mine, sizes, other_stock, 3 - player)
        history = self.history[player]
        def priority(move):
            src, dest, size = move
            tactical = 0
            if move == preferred:
                tactical = 2
            elif threat is not None and (dest == threat[1] or dest == threat[0]):
                tactical = 1
            return (tactical, history.get(move, 0), self.centrality[dest], size)

        initial_alpha = alpha
        best, best_move = -inf, None
        for move in sorted(moves, key=priority, reverse=True):
            src, dest, size = move
            dest_bit = self.bits[dest]
            dest_slot = 6 * dest + 2 * size
            child_code = code | (player << dest_slot)
            child_mine, child_theirs = mine | dest_bit, theirs & ~dest_bit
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
                revealed, revealed_size = self.top[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if self.active_wins[child_theirs]:
                            value = -mate + 1
                            if value > best:
                                best, best_move = value, move
                            continue
                if revealed:
                    child_sizes[revealed_size] |= source_bit

            value, _ = self.search(
                child_code, child_theirs, child_mine, tuple(child_sizes),
                other_stock, remaining, 3 - player, ply + 1, depth - 1, -beta, -alpha,
            )
            value = -value
            if value > best:
                best, best_move = value, move
            if value > alpha:
                alpha = value
            if alpha >= beta:
                history[move] = history.get(move, 0) + depth * depth
                break

        bound = UPPER if best <= initial_alpha else LOWER if best >= beta else EXACT
        if entry or len(self.table) < TABLE_LIMIT:
            self.table[key] = (depth, best, bound, best_move)
        return best, best_move

    def step(self, board, reserves, player, opponent):
        self.deadline = perf_counter() + constants.STEP_TIME_LIMIT - 0.14
        self.table.clear()
        self.history = ({}, {}, {})
        self.completed_depth = 0
        ply = 2 * self.turn_count + player - 1
        self.turn_count += 1

        code, self.obstacle, mine, theirs, sizes, stocks = self.encode(board, reserves, player)
        self.open_squares = self.full ^ self.obstacle
        self.allow_moves = constants.ALLOW_MOVES
        length = constants.WIN_LENGTH
        self.active_lines = tuple(line for line in self.lines[length] if not line & self.obstacle)
        self.active_wins, self.active_near = self.wins[length], self.near[length]
        self.weights = LINE_WEIGHTS[length]

        moves = self.generate(mine, sizes, stocks[0])
        if not moves:
            return None
        best = moves[0]
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                score, move = self.search(code, mine, theirs, sizes, *stocks,
                                          player, ply, depth, -inf, inf)
            except SearchTimeout:
                break
            if move is None:
                break
            best = move
            self.completed_depth = depth
            if abs(score) >= WIN - constants.MAX_PLIES:
                break
        src, dest, size = best
        return Move(None if src < 0 else self.cells[src], self.cells[dest], size)
