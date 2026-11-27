"""Student agent: eugenia2"""

from agents.agent import Agent
from store import register_agent
from helpers import (
    Move,
    random_move,
    check_move_validity,
    LINES,
)

import constants
import numpy as np
import time


WIN = 100000
_NN = 16

# Evaluation parameters
TOPV = (0.5, 1.5, 3.0)
PIN = 12.0

# Tactical search parameters
EXT_MARGIN = 6

# Memory parameters
TT_LIMIT = 250000
HISTORY_LIMIT = 2000

# Time budget
TIME_BUDGET = 1.6


class _Timeout(Exception):
    pass


@register_agent("student_agent_eugenia2")
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()

        self.name = "StudentAgent"

        rng = np.random.default_rng(2026)

        self.Z = [
            [
                [
                    int(rng.integers(1, 2**62))
                    for _ in range(4)
                ]
                for _ in range(3)
            ]
            for _ in range(_NN)
        ]

        # Search memory
        self.tt = {}
        self.killers = {}
        self.history = {}

        # Game tracking
        self.turn_count = 0
        self.base_ply = 0
        self.max_plies = 100
        self.ext_limit = 0

        # Diagnostics
        self.nodes = 0
        self.tt_hits = 0
        self.tt_cutoffs = 0
        self.extensions = 0

        self.last_depth = 0
        self.last_val = None
        self.prev_best = None

    # ========================================================
    # STATE REPRESENTATION
    # ========================================================

    def _retop(self, c):
        s = self.st[c]

        if s[0] == constants.OBSTACLE:
            self.to[c], self.ts[c] = 3, 99

        elif s[2]:
            self.to[c], self.ts[c] = s[2], 2

        elif s[1]:
            self.to[c], self.ts[c] = s[1], 1

        elif s[0]:
            self.to[c], self.ts[c] = s[0], 0

        else:
            self.to[c], self.ts[c] = 0, -1

    def _load(self, board, reserves):

        self.st = [[0, 0, 0] for _ in range(_NN)]
        self.to = [0] * _NN
        self.ts = [-1] * _NN

        self.h = 0

        for c in range(_NN):

            r, cc = divmod(c, 4)

            for s in range(3):

                v = int(board[r, cc, s])

                self.st[c][s] = v

                if v in (1, 2):
                    self.h ^= self.Z[c][s][v]

            self._retop(c)

        self.res = [[0] * 3 for _ in range(3)]

        for p in (1, 2):
            for s in range(3):
                self.res[p][s] = int(reserves[p, s])

        self.k = int(constants.WIN_LENGTH)
        self.max_plies = int(constants.MAX_PLIES)
        self.allow_moves = bool(constants.ALLOW_MOVES)

        # Exclude lines containing the obstacle.
        self.lines = [
            [r * 4 + c for r, c in ln]
            for ln in LINES[self.k]
            if all(
                self.st[r * 4 + c][0]
                != constants.OBSTACLE
                for r, c in ln
            )
        ]

        # Cell centrality and lines containing each cell.
        self.cw = [0] * _NN
        self.cell_lines = [[] for _ in range(_NN)]

        for ln in self.lines:
            for i in ln:
                self.cw[i] += 1
                self.cell_lines[i].append(ln)

        if self.k == 4:
            self.W = [0, 1, 8, 60, 0]
        else:
            self.W = [0, 3, 30, 0]

    def _make(self, p, m):

        src, d, s = m
        Z = self.Z

        if src >= 0:

            self.st[src][s] = 0
            self.h ^= Z[src][s][p]
            self._retop(src)

        else:
            self.res[p][s] -= 1

        self.st[d][s] = p
        self.h ^= Z[d][s][p]

        self._retop(d)

    def _undo(self, p, m):

        src, d, s = m
        Z = self.Z

        self.st[d][s] = 0
        self.h ^= Z[d][s][p]

        self._retop(d)

        if src >= 0:

            self.st[src][s] = p
            self.h ^= Z[src][s][p]

            self._retop(src)

        else:
            self.res[p][s] += 1

    # ========================================================
    # WINNER DETECTION
    # ========================================================

    def _has_line(self, who):

        to = self.to

        for ln in self.lines:

            for i in ln:

                if to[i] != who:
                    break

            else:
                return True

        return False

    def _result(self, mover):
        """
        +1: mover wins
        -1: opponent wins
         0: no winner

        Opponent is checked first because uncovering an
        opponent's winning line takes priority.
        """

        if self._has_line(3 - mover):
            return -1

        if self._has_line(mover):
            return 1

        return 0

    # ========================================================
    # EXACT IMMEDIATE WIN DETECTION
    # ========================================================

    def _win_move(self, p):
        """
        Return True if p has an immediate winning move.

        Assumes the current position is nonterminal.
        """

        to = self.to
        ts = self.ts

        res = self.res[p]

        if res[2] > 0:
            best_res = 2
        elif res[1] > 0:
            best_res = 1
        elif res[0] > 0:
            best_res = 0
        else:
            best_res = -1

        for ln in self.lines:

            gap = -1

            for i in ln:

                if to[i] != p:

                    if gap >= 0:
                        gap = -2
                        break

                    gap = i

            # Not exactly one missing square.
            if gap < 0:
                continue

            h = ts[gap]

            # A sufficiently large reserve piece wins.
            if best_res > h:
                return True

            if not self.allow_moves:
                continue

            # Check relocations.
            for c in range(_NN):

                if to[c] != p:
                    continue

                if ts[c] <= h:
                    continue

                # Moving within the winning line is allowed
                # if another friendly piece is revealed.
                if c in ln:

                    s = ts[c]
                    stack = self.st[c]

                    revealed = 0

                    for smaller in range(s - 1, -1, -1):

                        if stack[smaller]:
                            revealed = stack[smaller]
                            break

                    if revealed != p:
                        continue

                mv = (c, gap, ts[c])

                self._make(p, mv)

                try:
                    wins = self._result(p) == 1
                finally:
                    self._undo(p, mv)

                if wins:
                    return True

        return False

    def _has_legal_move(self, p):
        """
        Check whether at least one legal move exists,
        without generating and sorting all moves.
        """

        ts = self.ts
        to = self.to

        lowest = min(ts)

        res = self.res[p]

        for s in (2, 1, 0):

            if res[s] > 0 and s > lowest:
                return True

        if self.allow_moves:

            for c in range(_NN):

                if to[c] == p and ts[c] > lowest:
                    return True

        return False

    # ========================================================
    # SYMMETRIC EVALUATION
    # ========================================================

    def _eval(self, p):

        q = 3 - p

        to = self.to
        ts = self.ts
        st = self.st
        W = self.W

        score = 0.0

        # ----------------------------------------------------
        # 1. Winning line potential
        # ----------------------------------------------------

        for ln in self.lines:

            m = o = 0
            ms = osz = 0

            for i in ln:

                t = to[i]

                if t == p:

                    m += 1
                    ms += ts[i]

                elif t == q:

                    o += 1
                    osz += ts[i]

            if m and o:
                continue

            if m:
                score += W[m] + 0.3 * ms

            elif o:
                score -= W[o] + 0.3 * osz

        # ----------------------------------------------------
        # 2. Remaining reserves
        # ----------------------------------------------------

        rp = self.res[p]
        rq = self.res[q]

        score += 2.0 * (rp[2] - rq[2])
        score += 1.0 * (rp[1] - rq[1])

        # ----------------------------------------------------
        # 3. Visible piece values
        # 4. Pinned-piece penalties
        # ----------------------------------------------------

        cl = self.cell_lines

        for c in range(_NN):

            owner = to[c]

            if owner not in (1, 2):
                continue

            size = ts[c]

            sign = 1 if owner == p else -1

            score += sign * TOPV[size]

            if size == 0:
                continue

            stack = st[c]

            # Identify the piece that would be revealed.
            buried = 0

            for smaller in range(size - 1, -1, -1):

                if stack[smaller]:

                    buried = stack[smaller]
                    break

            if buried == 0 or buried == owner:
                continue

            # Is lifting this piece dangerous?
            for ln in cl[c]:

                for i in ln:

                    if i != c and to[i] != buried:
                        break

                else:

                    # Lifting this piece would reveal
                    # an enemy winning line.
                    score -= sign * PIN

                    break

        return score

    # ========================================================
    # MOVE GENERATION AND ORDERING
    # ========================================================

    def _gen(self, p, tt_move, ply):

        q = 3 - p

        to = self.to
        ts = self.ts
        cw = self.cw

        k = self.k

        kl = self.killers.get(ply, ())
        history = self.history

        mine_gaps = set()
        their_gaps = set()

        # Find squares that could complete a winning line.
        for ln in self.lines:

            mc = oc = 0
            mg = og = -1

            for i in ln:

                t = to[i]

                if t == p:
                    mc += 1
                else:
                    mg = i

                if t == q:
                    oc += 1
                else:
                    og = i

            if mc == k - 1:
                mine_gaps.add(mg)

            if oc == k - 1:
                their_gaps.add(og)

        out = []

        res = self.res[p]

        # ----------------------------------------------------
        # Reserve placements
        # ----------------------------------------------------

        for s in (0, 1, 2):

            if res[s] <= 0:
                continue

            for c in range(_NN):

                if ts[c] >= s:
                    continue

                sc = 2 * cw[c] + s

                if to[c] == q:
                    sc += 6 + 2 * s

                if c in their_gaps:
                    sc += 60

                if c in mine_gaps:
                    sc += 80

                out.append((sc, (-1, c, s)))

        # ----------------------------------------------------
        # Board relocations
        # ----------------------------------------------------

        if self.allow_moves:

            for c in range(_NN):

                if to[c] != p:
                    continue

                s = ts[c]

                for d in range(_NN):

                    if d == c or ts[d] >= s:
                        continue

                    sc = 2 * cw[d] - 2 * cw[c] + s

                    if to[d] == q:
                        sc += 6 + 2 * s

                    if d in their_gaps:
                        sc += 60

                    if d in mine_gaps:
                        sc += 80

                    out.append((sc, (c, d, s)))

        # ----------------------------------------------------
        # Memory-based move ordering
        # ----------------------------------------------------

        ordered = []

        for sc, m in out:

            # Transposition table best move.
            if m == tt_move:
                sc += 10000

            # Killer moves.
            elif m in kl:
                sc += 100

            # History heuristic.
            sc += min(
                40,
                history.get((p, m), 0) * 0.1
            )

            ordered.append((sc, m))

        ordered.sort(key=lambda x: -x[0])

        return [m for _, m in ordered]

    # ========================================================
    # TRANSPOSITION TABLE
    # ========================================================

    def _tt_key(self, p, ply, depth):
        """
        Include absolute ply when the search can reach
        the game cap.

        Include remaining tactical extension allowance
        because it changes the search horizon.
        """

        absolute_ply = self.base_ply + ply

        ext_left = max(0, self.ext_limit - ply)

        near_cap = (
                absolute_ply + max(depth, ext_left) + 1
                >= self.max_plies
        )

        if near_cap:

            return (
                self.h,
                p,
                absolute_ply,
                ext_left,
            )

        return (
            self.h,
            p,
            ext_left,
        )

    def _tt_store(self, key, depth, flag, value, move, ply):

        # Normalize mate scores.
        if value > WIN - 200:
            value += ply

        elif value < -WIN + 200:
            value -= ply

        old = self.tt.get(key)

        # Preserve deeper entries.
        if old is not None:

            if old[0] > depth:
                return

        elif len(self.tt) >= TT_LIMIT:

            # Do not clear the entire table during search.
            # Existing entries can still be updated.
            return

        self.tt[key] = (
            depth,
            flag,
            value,
            move,
        )

    # ========================================================
    # NEGAMAX + ALPHA-BETA
    # ========================================================

    def _negamax(self, depth, alpha, beta, p, ply):

        self.nodes += 1

        if (self.nodes & 127) == 0:

            if time.perf_counter() >= self.deadline:
                raise _Timeout()

        # ----------------------------------------------------
        # Draw limit
        # ----------------------------------------------------

        if self.base_ply + ply >= self.max_plies:
            return 0

        # ----------------------------------------------------
        # Tactical leaf evaluation
        # ----------------------------------------------------

        if depth == 0:

            # Check for immediate victory.
            if self._win_move(p):
                return WIN - ply

            # No legal move is a loss in the tournament rules.
            if not self._has_legal_move(p):

                if self.allow_moves:
                    return -(WIN - ply)

                return 0

            # Extend threatened positions.
            if (
                    ply < self.ext_limit
                    and self._win_move(3 - p)
            ):

                depth = 1
                self.extensions += 1

            else:
                return self._eval(p)

        # ----------------------------------------------------
        # Transposition table lookup
        # ----------------------------------------------------

        key = self._tt_key(p, ply, depth)

        entry = self.tt.get(key)

        tt_move = None

        if entry is not None:

            self.tt_hits += 1

            ed, flag, value, tt_move = entry

            # Restore root-relative mate scores.
            if value > WIN - 200:
                value -= ply

            elif value < -WIN + 200:
                value += ply

            if ed >= depth:

                if flag == 0:

                    self.tt_cutoffs += 1
                    return value

                # Use bounds only when they produce
                # a valid cutoff.
                if flag == 1 and value >= beta:

                    self.tt_cutoffs += 1
                    return value

                if flag == 2 and value <= alpha:

                    self.tt_cutoffs += 1
                    return value

        # ----------------------------------------------------
        # Generate moves
        # ----------------------------------------------------

        moves = self._gen(p, tt_move, ply)

        if not moves:

            if self.allow_moves:
                return -(WIN - ply)

            return 0

        q = 3 - p

        original_alpha = alpha
        original_beta = beta

        best = -WIN * 2
        best_move = None

        # ----------------------------------------------------
        # Search children
        # ----------------------------------------------------

        for m in moves:

            self._make(p, m)

            try:

                result = self._result(p)

                if result == 1:

                    value = WIN - ply

                elif result == -1:

                    value = -(WIN - ply)

                else:

                    value = -self._negamax(
                        depth - 1,
                        -beta,
                        -alpha,
                        q,
                        ply + 1,
                        )

            finally:

                self._undo(p, m)

            if value > best:

                best = value
                best_move = m

            if value > alpha:

                alpha = value

            # ------------------------------------------------
            # Beta cutoff
            # ------------------------------------------------

            if alpha >= beta:

                # Remember killer moves.
                killers = self.killers.setdefault(
                    ply, []
                )

                if m not in killers:

                    killers.insert(0, m)

                    del killers[2:]

                # Remember moves that frequently
                # cause successful cutoffs.
                hk = (p, m)

                self.history[hk] = min(
                    HISTORY_LIMIT,
                    self.history.get(hk, 0)
                    + depth * depth,
                    )

                break

        # ----------------------------------------------------
        # Store search result
        # ----------------------------------------------------

        if best <= original_alpha:
            flag = 2       # Upper bound

        elif best >= original_beta:
            flag = 1       # Lower bound

        else:
            flag = 0       # Exact

        self._tt_store(
            key,
            depth,
            flag,
            best,
            best_move,
            ply,
        )

        return best

    # ========================================================
    # ITERATIVE DEEPENING
    # ========================================================

    def _search_root(self, p):

        q = 3 - p

        moves = self._gen(
            p,
            self.prev_best,
            0,
        )

        if not moves:
            return None

        best_move = moves[0]

        if len(moves) == 1:
            return best_move

        # ----------------------------------------------------
        # Safe fallback and immediate root wins
        # ----------------------------------------------------

        safe_moves = []

        for m in moves:

            self._make(p, m)

            try:

                result = self._result(p)

                if result == 1:

                    self.last_depth = 1
                    self.last_val = WIN

                    return m

                if result == -1:
                    continue

                # Reaching the game cap is a draw.
                if self.base_ply + 1 >= self.max_plies:

                    safe_moves.append(m)

                elif not self._win_move(q):

                    safe_moves.append(m)

            finally:

                self._undo(p, m)

        # If safe moves exist, there is no need to consider
        # moves that immediately lose.
        if safe_moves:

            moves = safe_moves
            best_move = moves[0]

        if len(moves) == 1:
            return best_move

        max_depth = min(
            40,
            max(1, self.max_plies - self.base_ply),
        )

        depth = 1

        while depth <= max_depth:

            if time.perf_counter() >= self.deadline:
                break

            self.ext_limit = depth + EXT_MARGIN

            alpha = -WIN * 2
            beta = WIN * 2

            iteration_best = None
            iteration_value = -WIN * 2

            try:

                for m in moves:

                    if time.perf_counter() >= self.deadline:
                        raise _Timeout()

                    self._make(p, m)

                    try:

                        result = self._result(p)

                        if result == 1:

                            value = WIN

                        elif result == -1:

                            value = -WIN

                        else:

                            value = -self._negamax(
                                depth - 1,
                                -beta,
                                -alpha,
                                q,
                                1,
                                )

                    finally:

                        self._undo(p, m)

                    if value > iteration_value:

                        iteration_value = value
                        iteration_best = m

                    alpha = max(alpha, value)

            except _Timeout:

                # Keep the best move from the last
                # fully completed iteration.
                break

            if iteration_best is None:
                break

            best_move = iteration_best

            self.prev_best = iteration_best
            self.last_depth = depth
            self.last_val = iteration_value

            # Search previous best move first.
            moves.remove(iteration_best)
            moves.insert(0, iteration_best)

            # Stop when a forced outcome is found.
            if abs(iteration_value) > WIN - 100:
                break

            depth += 1

        return best_move

    # ========================================================
    # AGENT INTERFACE
    # ========================================================

    def step(self, board, reserves, player, opponent):

        start = time.perf_counter()

        budget = min(
            TIME_BUDGET,
            constants.STEP_TIME_LIMIT - 0.35,
            )

        self.deadline = start + budget

        self.nodes = 0
        self.tt_hits = 0
        self.tt_cutoffs = 0
        self.extensions = 0

        self.prev_best = None
        self.last_depth = 0
        self.last_val = None

        self.killers = {}

        # Detect a new game if the agent object is reused.
        npieces = int(
            ((board == 1) | (board == 2)).sum()
        )

        if self.turn_count > 0 and npieces <= 1:

            self.turn_count = 0
            self.tt.clear()
            self.history.clear()

        # Absolute game ply.
        self.base_ply = (
                2 * self.turn_count + player - 1
        )

        self.turn_count += 1

        # Clear an oversized table between turns,
        # not during an active search.
        if len(self.tt) >= TT_LIMIT:
            self.tt.clear()

        # Gradually decay history scores.
        self.history = {
            key: value // 2
            for key, value in self.history.items()
            if value > 1
        }

        try:

            self._load(board, reserves)

            m = self._search_root(player)

            if m is None:
                return random_move(
                    board, reserves, player
                )

            src, d, s = m

            move = Move(
                None if src < 0 else (
                    src // 4,
                    src % 4,
                ),
                (d // 4, d % 4),
                s,
            )

            valid = check_move_validity(
                board,
                reserves,
                player,
                move,
            )

            # Support helpers returning either a boolean
            # or a (boolean, reason) tuple.
            if isinstance(valid, tuple):
                valid = valid[0]

            if valid:
                return move

        except Exception:

            # Safety fallback.
            pass

        return random_move(
            board,
            reserves,
            player,
        )