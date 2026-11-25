"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view,
                     check_move_validity, LINES)
import constants
from constants import *
import numpy as np
import time

WIN = 100000
_NN = 16


class _Timeout(Exception):
    pass


@register_agent("student_agent_eug_3")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        rng = np.random.default_rng(2026)
        # Zobrist[cell][size][owner]; reserves are implied by the board, so not hashed.
        self.Z = [[[int(rng.integers(1, 2**62)) for _ in range(4)]
                   for _ in range(3)] for _ in range(_NN)]
        self.tt = {}
        self.killers = {}

    # ---------- state ----------
    def _retop(self, c):
        s = self.st[c]
        if s[0] == OBSTACLE:
            self.to[c], self.ts[c] = 3, 99      # nothing can ever be placed here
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
        self.allow_moves = bool(constants.ALLOW_MOVES)
        self.lines = [[r * 4 + c for r, c in ln] for ln in LINES[self.k]
                      if all(self.st[r * 4 + c][0] != OBSTACLE for r, c in ln)]
        self.cw = [0] * _NN
        for ln in self.lines:
            for i in ln:
                self.cw[i] += 1
        if self.k == 4:
            self.W = [0, 1, 8, 60]
        else:
            self.W = [0, 3, 30]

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
        """+1 mover wins, -1 opponent wins (uncovering rule: opponent checked first), 0 none."""
        if self._has_line(3 - mover):
            return -1
        if self._has_line(mover):
            return 1
        return 0

    # ---------- evaluation (from p's point of view) ----------
    def _eval(self, p):
        q = 3 - p
        to, ts, W = self.to, self.ts, self.W
        score = 0.0
        for ln in self.lines:
            m = o = 0
            ms = 0
            for i in ln:
                t = to[i]
                if t == p:
                    m += 1
                    ms += ts[i]
                elif t == q:
                    o += 1
            if m and o:
                continue
            if m:
                score += W[m] + 0.3 * ms
            elif o:
                score -= W[o]
        rp, rq = self.res[p], self.res[q]
        score += 2.0 * (rp[2] - rq[2]) + 1.0 * (rp[1] - rq[1])
        return score

    # ---------- move generation + ordering ----------
    def _gen(self, p, tt_move, ply):
        q = 3 - p
        to, ts, cw = self.to, self.ts, self.cw
        kl = self.killers.get(ply, ())
        out = []
        res = self.res[p]
        for s in (0, 1, 2):
            if res[s] > 0:
                for c in range(_NN):
                    if ts[c] < s:
                        sc = 2 * cw[c] + s + (6 + 2 * s if to[c] == q else 0)
                        out.append((sc, (-1, c, s)))
        if self.allow_moves:
            for c in range(_NN):
                if to[c] != p:
                    continue
                s = ts[c]
                for d in range(_NN):
                    if d != c and ts[d] < s:
                        sc = 2 * cw[d] - 2 * cw[c] + s + (6 + 2 * s if to[d] == q else 0)
                        out.append((sc, (c, d, s)))
        res_list = []
        for sc, m in out:
            if m == tt_move:
                sc += 10000
            elif m in kl:
                sc += 50
            res_list.append((sc, m))
        res_list.sort(key=lambda x: -x[0])
        return [m for _, m in res_list]

    # ---------- search ----------
    def _negamax(self, depth, alpha, beta, p, ply):
        self.nodes += 1
        if (self.nodes & 255) == 0 and time.perf_counter() > self.deadline:
            raise _Timeout()
        if depth == 0:
            return self._eval(p)
        key = (self.h, p)
        e = self.tt.get(key)
        tt_move = None
        if e is not None:
            ed, flag, val, tm = e
            tt_move = tm
            if ed >= depth:
                if flag == 0:
                    return val
                if flag == 1 and val > alpha:
                    alpha = val
                elif flag == 2 and val < beta:
                    beta = val
                if alpha >= beta:
                    return val
        moves = self._gen(p, tt_move, ply)
        if not moves:
            return -(WIN - ply)                  # no legal move = loss
        q = 3 - p
        a0 = alpha
        best = -WIN * 2
        best_m = None
        for m in moves:
            self._make(p, m)
            r = self._result(p)
            if r == 1:
                v = WIN - ply
            elif r == -1:
                v = -(WIN - ply)
            else:
                try:
                    v = -self._negamax(depth - 1, -beta, -alpha, q, ply + 1)
                except _Timeout:
                    self._undo(p, m)
                    raise
            self._undo(p, m)
            if v > best:
                best, best_m = v, m
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        kl = self.killers.setdefault(ply, [])
                        if m not in kl:
                            kl.insert(0, m)
                            del kl[2:]
                        break
        flag = 0 if a0 < best < beta else (1 if best >= beta else 2)
        if len(self.tt) > 400000:
            self.tt.clear()
        self.tt[key] = (depth, flag, best, best_m)
        return best

    def _search_root(self, p):
        q = 3 - p
        moves = self._gen(p, self.prev_best, 0)
        best_move = moves[0]
        depth = 1
        while depth <= 40:
            alpha, beta = -WIN * 2, WIN * 2
            it_best, it_val = None, -WIN * 2
            try:
                for m in moves:
                    self._make(p, m)
                    r = self._result(p)
                    if r == 1:
                        v = WIN
                    elif r == -1:
                        v = -WIN
                    else:
                        try:
                            v = -self._negamax(depth - 1, -beta, -alpha, q, 1)
                        except _Timeout:
                            self._undo(p, m)
                            raise
                    self._undo(p, m)
                    if v > it_val:
                        it_val, it_best = v, m
                        alpha = max(alpha, v)
            except _Timeout:
                break
            best_move = it_best
            self.prev_best = it_best
            self.last_depth, self.last_val = depth, it_val
            # reorder: best first for the next iteration
            moves.remove(it_best)
            moves.insert(0, it_best)
            if abs(it_val) > WIN - 100:          # forced result found
                break
            depth += 1
        return best_move

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        budget = min(1.5, STEP_TIME_LIMIT - 0.4)
        self.deadline = start + budget
        self.nodes = 0
        self.prev_best = None
        self.last_depth = 0
        self.killers = {}
        try:
            self._load(board, reserves)
            m = self._search_root(player)
            src, d, s = m
            move = Move(None if src < 0 else (src // 4, src % 4),
                        (d // 4, d % 4), s)
            if check_move_validity(board, reserves, player, move):
                return move
        except Exception:
            pass
        return random_move(board, reserves, player)   # safety net