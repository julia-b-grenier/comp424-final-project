import time
from agents.agent import Agent
from helpers import Move, LINES
from store import register_agent
import constants

MATE = 1000000
INF = 2000000
EXACT, LOWER, UPPER = 0, 1, 2

# Each stack is six bits: two owner bits per size.
TOP_OWNER = [0] * 64
TOP_SIZE = [-1] * 64
REVEAL = [[0] * 3 for _ in range(64)]

for x in range(64):
    for s in (2, 1, 0):
        p = (x >> (2 * s)) & 3
        if p:
            TOP_OWNER[x], TOP_SIZE[x] = p, s
            break
    for s in range(3):
        for low in range(s - 1, -1, -1):
            p = (x >> (2 * low)) & 3
            if p:
                REVEAL[x][s] = p
                break


class _Timeout(Exception):
    pass


@register_agent("student_agent")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgentV3"
        self.turn_count = 0
        self.tt = {}
        self.history = {}
        self.nodes = 0

    def _init_position(self, board, reserves):
        self.cells = [0] * 16
        self.owners = [0] * 16
        self.sizes = [-1] * 16
        self.obstacle = -1
        self.bits = [0, 0, 0, 0]

        for i in range(16):
            r, c = divmod(i, 4)
            if int(board[r, c, 0]) == 3:
                self.obstacle = i
                self.owners[i] = 3
                self.bits[3] |= 1 << i
                continue

            x = sum(int(board[r, c, s]) << (2 * s) for s in range(3))
            self.cells[i] = x
            p = TOP_OWNER[x]
            self.owners[i] = p
            self.sizes[i] = TOP_SIZE[x]
            if p:
                self.bits[p] |= 1 << i

        self.res = [
            [int(reserves[p, s]) for s in range(3)]
            for p in range(3)
        ]

        self.lines = tuple(
            sum(1 << (4 * r + c) for r, c in line)
            for line in LINES[constants.WIN_LENGTH]
            if all(4 * r + c != self.obstacle for r, c in line)
        )

        self.cell_lines = [[] for _ in range(16)]
        for mask in self.lines:
            for i in range(16):
                if mask & (1 << i):
                    self.cell_lines[i].append(mask)

        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH

    def _apply(self, move, side):
        src, dst, size = move

        # Remove a moving piece from its source, revealing anything beneath.
        if src >= 0:
            if size == 2:
                self.large_bits[side] &= ~(1 << src)

            old = self.cells[src]
            self.bits[side] &= ~(1 << src)
            new = old & ~(3 << (2 * size))
            self.cells[src] = new

            p = TOP_OWNER[new]
            self.owners[src] = p
            self.sizes[src] = TOP_SIZE[new]

            if p:
                self.bits[p] |= 1 << src
        else:
            self.res[side][size] -= 1

        old_dst_owner = self.owners[dst]
        if old_dst_owner:
            self.bits[old_dst_owner] &= ~(1 << dst)

        self.cells[dst] |= side << (2 * size)

        if size == 2:
            self.large_bits[side] |= 1 << dst

        self.owners[dst] = side
        self.sizes[dst] = size
        self.bits[side] |= 1 << dst

    def _undo(self, move, side):
        src, dst, size = move

        self.bits[side] &= ~(1 << dst)

        if size == 2:
            self.large_bits[side] &= ~(1 << dst)

        self.cells[dst] &= ~(3 << (2 * size))

        p = TOP_OWNER[self.cells[dst]]
        self.owners[dst] = p
        self.sizes[dst] = TOP_SIZE[self.cells[dst]]

        if p:
            self.bits[p] |= 1 << dst

        if src >= 0:
            old_owner = self.owners[src]
            if old_owner:
                self.bits[old_owner] &= ~(1 << src)

            self.cells[src] |= side << (2 * size)

            if size == 2:
                self.large_bits[side] |= 1 << src

            self.owners[src] = side
            self.sizes[src] = size
            self.bits[side] |= 1 << src
        else:
            self.res[side][size] += 1

    def _winner(self, mover):
        # Opponent wins first if moving uncovered their completed line.
        for p in (3 - mover, mover):
            b = self.bits[p]
            for mask in self.lines:
                if b & mask == mask:
                    return p
        return 0

    def _moves(self, side):
        moves = []
        targets = [[], [], []]

        for dst in range(16):
            if dst == self.obstacle:
                continue

            sz = self.sizes[dst]
            for size in range(sz + 1, 3):
                targets[size].append(dst)

        # Placements from reserve.
        for size in range(3):
            if self.res[side][size]:
                moves.extend(
                    (-1, dst, size)
                    for dst in targets[size]
                )

        # Relocations of visible pieces.
        if self.allow_moves:
            for src in range(16):
                if self.owners[src] == side:
                    size = self.sizes[src]
                    moves.extend(
                        (src, dst, size)
                        for dst in targets[size]
                        if dst != src
                    )

        return moves

    def _evaluate(self, side):
        opp = 3 - side
        score = 0

        # Evaluate winning lines, including mixed lines that can be
        # converted by covering an opponent's smaller pieces.
        for mask in self.lines:
            mine = (self.bits[side] & mask).bit_count()
            theirs = (self.bits[opp] & mask).bit_count()

            if not mine and not theirs:
                continue

            for p, q, count, sign in (
                    (side, opp, mine, 1),
                    (opp, side, theirs, -1),
            ):
                if not count:
                    continue

                can_cover = False
                for s in (1, 2):
                    if self.res[p][s]:
                        can_cover = True
                        break

                if not can_cover and self.allow_moves:
                    can_cover = any(
                        self.owners[i] == p
                        and self.sizes[i] > 0
                        and not (mask & (1 << i))
                        for i in range(16)
                    )

                # An opponent's large piece cannot be covered.
                impossible = bool(
                    self.bits[q] & mask & self.large_bits[q]
                )
                if impossible:
                    continue

                if theirs if p == side else mine:
                    if not can_cover:
                        continue
                    factor = 0.35
                else:
                    factor = 1.0

                weights = (
                    (0, 3, 20, 130, 1000)
                    if self.win_length == 4
                    else (0, 12, 95, 1000)
                )

                score += int(sign * factor * weights[count])

        # Reward durable pieces and pieces suppressing opponents.
        for i in range(16):
            p = self.owners[i]
            if p in (1, 2):
                sign = 1 if p == side else -1
                score += sign * (2 + 2 * self.sizes[i])

                if (
                        self.sizes[i]
                        and REVEAL[self.cells[i]][self.sizes[i]] == 3 - p
                ):
                    score += sign * 3

        # Reserve pieces provide future flexibility.
        for s, w in ((0, 1), (1, 3), (2, 6)):
            score += w * (
                    self.res[side][s] - self.res[opp][s]
            )

        return score

    def _rank(self, move, side, preferred=None):
        if move == preferred:
            return 10000000

        src, dst, size = move
        p = self.owners[dst]

        score = self.history.get((side, move), 0)
        score += 5 * len(self.cell_lines[dst]) + 4 * size

        if p == 3 - side:
            score += 65 + 12 * (size - self.sizes[dst])
        elif p == side:
            score -= 22

        if src < 0:
            score += 15 + 3 * size
        else:
            score -= 4 * len(self.cell_lines[src])

            if REVEAL[self.cells[src]][size] == 3 - side:
                score -= 35

        return score

    def _check_clock(self):
        self.nodes += 1
        if (
                (self.nodes & 127) == 0
                and time.perf_counter() >= self.deadline
        ):
            raise _Timeout

    def _key(self, side, ply):
        return (
            bytes(self.cells),
            bytes(self.res[1] + self.res[2]),
            side,
            min(100, constants.MAX_PLIES - ply),
        )

    def _has_one_move_win(self, side):
        """Check whether a legal move wins immediately."""
        occupied = self.bits[side]

        if not any(
                (occupied & mask).bit_count() >= self.win_length - 1
                for mask in self.lines
        ):
            return False

        for move in self._moves(side):
            self._check_clock()
            self._apply(move, side)

            try:
                if self._winner(side) == side:
                    return True
            finally:
                self._undo(move, side)

        return False

    def _search(self, side, depth, alpha, beta, ply, winner=0):
        self._check_clock()

        if winner:
            return (
                MATE - ply
                if winner == side
                else -MATE + ply
            )

        if ply >= constants.MAX_PLIES:
            return 0

        key = self._key(side, ply)
        entry = self.tt.get(key)
        preferred = entry[3] if entry else None
        orig_alpha, orig_beta = alpha, beta

        if entry and entry[0] >= depth:
            _, value, flag, _ = entry

            if flag == EXACT:
                return value

            if flag == LOWER:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)

            if alpha >= beta:
                return value

        if depth <= 0:
            # Never overlook an immediate win at a search leaf.
            if self._has_one_move_win(side):
                return MATE - ply - 1
            return self._evaluate(side)

        moves = self._moves(side)

        if not moves:
            if self.allow_moves:
                return -MATE + ply

            if not self._moves(3 - side):
                return 0

            return -self._search(
                3 - side, depth - 1,
                -beta, -alpha, ply + 1
            )

        moves.sort(
            key=lambda m: self._rank(m, side, preferred),
            reverse=True,
        )

        best = -INF
        best_move = None

        for move in moves:
            self._apply(move, side)

            try:
                w = self._winner(side)

                if w:
                    value = (
                        MATE - ply - 1
                        if w == side
                        else -MATE + ply + 1
                    )
                else:
                    value = -self._search(
                        3 - side,
                        depth - 1,
                        -beta,
                        -alpha,
                        ply + 1,
                        )
            finally:
                self._undo(move, side)

            if value > best:
                best, best_move = value, move

            if value > alpha:
                alpha = value

            if alpha >= beta:
                self.history[(side, move)] = min(
                    3000,
                    self.history.get((side, move), 0)
                    + depth * depth,
                    )
                break

        flag = (
            UPPER if best <= orig_alpha
            else LOWER if best >= orig_beta
            else EXACT
        )

        if len(self.tt) < 80000:
            self.tt[key] = (depth, best, flag, best_move)

        return best

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        self.deadline = start + max(
            0.05,
            min(1.72, constants.STEP_TIME_LIMIT - 0.28),
        )

        self._init_position(board, reserves)

        self.large_bits = [0, 0, 0]
        for i in range(16):
            if (
                    self.sizes[i] == 2
                    and self.owners[i] in (1, 2)
            ):
                self.large_bits[self.owners[i]] |= 1 << i

        self.nodes = 0

        ply = 2 * self.turn_count + (player - 1)
        self.turn_count += 1

        moves = self._moves(player)
        if not moves:
            return None

        best = moves[0]

        # Check for an immediate winning move.
        for move in moves:
            self._apply(move, player)

            try:
                w = self._winner(player)
            finally:
                self._undo(move, player)

            if w == player:
                return self._to_move(move)

        if len(self.tt) >= 80000:
            self.tt.clear()

        # Order promising moves before starting iterative deepening.
        moves.sort(
            key=lambda m: self._rank(m, player),
            reverse=True,
        )
        best = moves[0]

        for depth in range(1, 30):
            if time.perf_counter() >= self.deadline:
                break

            alpha = -INF
            iteration_best = None
            iteration_score = -INF

            try:
                moves.sort(
                    key=lambda m: (
                        m == best,
                        self._rank(m, player),
                    ),
                    reverse=True,
                )

                for move in moves:
                    self._check_clock()
                    self._apply(move, player)

                    try:
                        w = self._winner(player)

                        if w:
                            score = (
                                MATE - ply - 1
                                if w == player
                                else -MATE + ply + 1
                            )
                        else:
                            score = -self._search(
                                opponent,
                                depth - 1,
                                -INF,
                                -alpha,
                                ply + 1,
                                )
                    finally:
                        self._undo(move, player)

                    if score > iteration_score:
                        iteration_score = score
                        iteration_best = move

                    alpha = max(alpha, score)

                # Only use a fully completed iteration.
                if iteration_best is not None:
                    best = iteration_best

                if iteration_score >= MATE - constants.MAX_PLIES:
                    break

            except _Timeout:
                break

        return self._to_move(best)

    @staticmethod
    def _to_move(move):
        src, dst, size = move

        return Move(
            None if src < 0 else divmod(src, 4),
            divmod(dst, 4),
            size,
        )
