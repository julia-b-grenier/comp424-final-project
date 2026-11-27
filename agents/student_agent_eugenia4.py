"""Eugenia4: bitboard iterative-deepening PVS with exact tactics, fork/pin evaluation,
threat extensions, ply-aware transposition table and repetition tie-breaking.

State: 6 bits per cell (slot S|M<<2|L<<4, each slot 0 empty / 1 / 2 / 3 obstacle) packed in one
int, plus bitmasks of top-piece owners and sizes. Search is purely functional (no make/undo),
so a timeout can never leave corrupted state.
"""
from time import perf_counter

import constants
from agents.agent import Agent
from helpers import LINES, Move, check_move_validity, random_move
from store import register_agent

MATE = 100_000
MATE_BOUND = MATE - 300
INF = 10 ** 9
EXACT, LOWER, UPPER = 0, 1, 2
BOARD_BITS = 6 * constants.BOARD_SIZE ** 2          # 96
TT_LIMIT = 300_000          # hard cap while searching
TT_KEEP = 150_000           # cleared at the start of a move if larger than this
TIME_BUDGET = 1.60          # seconds per move (limit is 2.0)
MAX_EXT = 4                 # threat extensions allowed along one path
PIN = 16.0
LINE_WEIGHTS = {3: (0, 6, 42, 0), 4: (0, 5, 20, 68, 0)}
DIV = (1.0, 2.6, 6.76, 17.6, 45.7)
FORK = (0, 45, 130)         # penalty for 0 / 1 / 2+ opponent winning cells (opponent not to move)


class SearchTimeout(Exception):
    pass


@register_agent("student_agent_eugenia4")
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgentEugenia4"
        self.turn_count = 0
        self.completed_depth = 0
        self.last_score = 0
        self.last_nodes = 0
        self.table = {}
        self.history = {1: {}, 2: {}}
        self.killers = {}
        self.seen = {}
        self.nodes = 0
        self.root_best = None
        n = constants.BOARD_SIZE
        self.cells = tuple((r, c) for r in range(n) for c in range(n))
        self.bits = tuple(1 << i for i in range(len(self.cells)))
        self.full = (1 << len(self.cells)) - 1
        index = {cell: i for i, cell in enumerate(self.cells)}
        self.line_masks = {
            k: tuple(sum(self.bits[index[c]] for c in line) for line in lines)
            for k, lines in LINES.items()
        }
        # top[stack] = (owner, size) of the top piece; (0, -1) empty. rev[stack] = what is
        # revealed when the top piece is lifted.
        top = []
        for stack in range(64):
            low, mid, high = stack & 3, (stack >> 2) & 3, (stack >> 4) & 3
            if high:
                top.append((high, 2))
            elif mid:
                top.append((mid, 1))
            elif low:
                top.append((low, 0))
            else:
                top.append((0, -1))
        self.top = tuple(top)
        rev = []
        for stack in range(64):
            high, mid = (stack >> 4) & 3, (stack >> 2) & 3
            rest = (stack & 15) if high else (stack & 3) if mid else 0
            rev.append(top[rest])
        self.rev = tuple(rev)
        self.tables = {}
        self._tables(int(constants.WIN_LENGTH))

    # ------------------------------------------------------------------ tables
    def _tables(self, k):
        if k in self.tables:
            return self.tables[k]
        wins = bytearray(self.full + 1)
        near = [[] for _ in range(self.full + 1)]
        for line in self.line_masks[k]:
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
        self.tables[k] = (wins, near)
        return self.tables[k]

    def _setup(self, obstacle):
        k = int(constants.WIN_LENGTH)
        self.k = k
        self.obstacle = obstacle
        self.open_squares = self.full ^ obstacle
        self.allow_moves = bool(constants.ALLOW_MOVES)
        self.max_plies = int(constants.MAX_PLIES)
        self.active_wins, self.active_near = self._tables(k)
        self.active_lines = tuple(l for l in self.line_masks[k] if not l & obstacle)
        self.weights = LINE_WEIGHTS[k]
        cw = [0] * len(self.cells)
        for line in self.active_lines:
            for i in range(len(self.cells)):
                if line & self.bits[i]:
                    cw[i] += 1
        self.cw = cw

    # ------------------------------------------------------------------ encoding
    def encode(self, board, reserves, player):
        code = obstacle = mine = theirs = 0
        sizes = [0, 0, 0]
        top = self.top
        for i, stack in enumerate(cell for row in board.tolist() for cell in row):
            low, mid, high = stack
            s = low | (mid << 2) | (high << 4)
            code |= s << (6 * i)
            bit = self.bits[i]
            if low == constants.OBSTACLE:
                obstacle |= bit
                continue
            owner, size = top[s]
            if owner:
                sizes[size] |= bit
                if owner == player:
                    mine |= bit
                else:
                    theirs |= bit
        stocks = tuple(sum(int(reserves[p, s]) << (2 * s) for s in range(3))
                       for p in (player, 3 - player))
        return code, obstacle, mine, theirs, tuple(sizes), stocks

    # ------------------------------------------------------------------ tactics
    def win_scan(self, code, mine, theirs, sizes, stock, player, collect=False):
        """Exact immediate-win detection for `player` (to move) with top mask `mine`.

        collect=False: return the first winning move (src, dest, size) or None.
        collect=True : return the bitmask of cells where `player` could complete a line.
        Handles covering, lifting (reveal of own / opponent piece) and the opponent-first rule.
        """
        cells = 0
        wins = self.active_wins
        top = self.top
        allow = self.allow_moves
        for line, gap in self.active_near[mine]:
            if gap & self.obstacle or cells & gap:
                continue
            dest = gap.bit_length() - 1
            stack = (code >> (6 * dest)) & 63
            for size in range(top[stack][1] + 1, 3):
                found = None
                if (stock >> (2 * size)) & 3:
                    found = (-1, dest, size)
                elif allow:
                    sources = mine & sizes[size]
                    while sources:
                        sb = sources & -sources
                        sources ^= sb
                        src = sb.bit_length() - 1
                        below = (code >> (6 * src)) & ((1 << (2 * size)) - 1)
                        revealed = top[below][0]
                        if revealed == player:
                            found = (src, dest, size)
                            break
                        if sb & line:
                            continue
                        if not revealed or not wins[(theirs & ~gap) | sb]:
                            found = (src, dest, size)
                            break
                if found is not None:
                    if not collect:
                        return found
                    cells |= gap
                    break
        return cells if collect else None

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, code, mine, theirs, sizes, stock, other, player, opp_cells):
        """Score from the side to move's view. Symmetric except for tempo: the side to move
        has no win-in-one (already checked), the other side's winning cells are counted
        exactly (opp_cells = number of distinct cells)."""
        S, M, L = sizes
        W = self.weights
        wins = self.active_wins
        rev = self.rev
        allow = self.allow_moves
        total = 0.0
        for owned, opp, res, sign, me, you in (
            (mine, theirs, stock, 1, player, 3 - player),
            (theirs, mine, other, -1, 3 - player, player),
        ):
            rs, rm, rl = res & 3, (res >> 2) & 3, res >> 4
            nl = (owned & L).bit_count()
            nm = (owned & M).bit_count()
            ns = (owned & S).bit_count()
            score = rs + 2.2 * rm + 4.8 * rl + 1.4 * ns + 3.2 * nm + 6.0 * nl
            avail_l = rl + (nl if allow else 0)
            avail_m = rm + (nm if allow else 0)
            for line in self.active_lines:
                held = owned & line
                if not held:
                    continue
                val = W[held.bit_count()] + 4.5 * (held & L).bit_count()
                blockers = opp & line
                if blockers:
                    if blockers & L:
                        continue                       # can never be covered: line is dead
                    mb = (blockers & M).bit_count()
                    sb = (blockers & S).bit_count()
                    if mb > avail_l or mb + sb > avail_l + avail_m:
                        continue                       # not enough covering material
                    val /= DIV[mb + sb]
                score += val
            # pins: lifting this piece would reveal a piece that completes a line for `you`
            bits = owned
            while bits:
                b = bits & -bits
                bits ^= b
                ro = rev[(code >> (6 * (b.bit_length() - 1))) & 63][0]
                if ro:
                    if ro == you:
                        if wins[opp | b]:
                            score -= PIN
                    elif ro == me:
                        score += 1.5                   # hidden own piece underneath
            total += sign * score
        total -= FORK[opp_cells if opp_cells < 2 else 2]
        return int(total)

    # ------------------------------------------------------------------ moves
    def generate(self, mine, sizes, stock):
        moves = []
        dests = self.open_squares & ~(sizes[0] | sizes[1] | sizes[2])
        allow = self.allow_moves
        for size in range(3):
            sources = (mine & sizes[size]) if allow else 0
            place = (stock >> (2 * size)) & 3
            if place or sources:
                targets = dests
                while targets:
                    gap = targets & -targets
                    targets ^= gap
                    dest = gap.bit_length() - 1
                    if place:
                        moves.append((-1, dest, size))
                    rem = sources
                    while rem:
                        b = rem & -rem
                        rem ^= b
                        moves.append((b.bit_length() - 1, dest, size))
            dests |= sizes[size]
        return moves

    def apply(self, code, mine, theirs, sizes, stock, player, move):
        """Play `move`. Returns (code, mover_mask, opp_mask, sizes, mover_stock), or None if
        the move reveals an opponent line (the mover loses, opponent checked first)."""
        src, dest, size = move
        dbit = self.bits[dest]
        ccode = code | (player << (6 * dest + 2 * size))
        cmine = mine | dbit
        ctheirs = theirs & ~dbit
        csizes = [m & ~dbit for m in sizes]
        csizes[size] |= dbit
        if src < 0:
            stock -= 1 << (2 * size)
        else:
            sbit = self.bits[src]
            ccode ^= player << (6 * src + 2 * size)
            csizes[size] ^= sbit
            revealed, rsize = self.top[(ccode >> (6 * src)) & 63]
            if revealed != player:
                cmine ^= sbit
                if revealed:
                    ctheirs |= sbit
                    if self.active_wins[ctheirs]:
                        return None
            if revealed:
                csizes[rsize] |= sbit
        return ccode, cmine, ctheirs, tuple(csizes), stock

    def order(self, moves, pref, tcells, theirs, ply, player):
        kil = self.killers.get(ply)
        hist = self.history[player]
        cw, bits = self.cw, self.bits
        danger = 0
        if tcells:
            for line, gap in self.active_near[theirs]:
                if not gap & self.obstacle:
                    danger |= line
        out = []
        for m in moves:
            src, dest, size = m
            db = bits[dest]
            s = cw[dest] * 4 + size * 2 + hist.get(m, 0)
            if db & theirs:
                s += 6
            if src >= 0:
                s -= cw[src] * 2
            if tcells:
                if db & tcells:
                    s += 4000
                elif db & danger:
                    s += 2000
            if m == pref:
                s += 10_000_000
            elif kil:
                if m == kil[0]:
                    s += 3000
                elif len(kil) > 1 and m == kil[1]:
                    s += 2500
            out.append((s, m))
        out.sort(reverse=True)
        return [m for _, m in out]

    # ------------------------------------------------------------------ search
    def search(self, code, mine, theirs, sizes, stock, other, player, ply, depth, alpha, beta, ext):
        self.nodes += 1
        if not self.nodes & 63 and perf_counter() >= self.deadline:
            raise SearchTimeout
        wins = self.active_wins
        if wins[mine]:                      # we hold a line: opponent revealed it by lifting
            return MATE - ply
        if wins[theirs]:
            return -(MATE - ply)
        if ply >= self.max_plies:
            return 0

        requested_depth = depth
        key = (self.pos_key(code, stock, other, player), ply, ext, depth)
        if not self.has_move(mine, sizes, stock):
            if self.allow_moves:
                return -(MATE - ply)
            if not self.has_move(theirs, sizes, other):
                return 0
            return -self.search(code, theirs, mine, sizes, other, stock,
                                3 - player, ply + 1, max(0, depth - 1),
                                -beta, -alpha, ext)

        table = self.table
        entry = table.get(key)
        pref = None
        if entry is not None:
            ed, ev, eb, pref = entry
            if ev > MATE_BOUND:
                ev -= ply
            elif ev < -MATE_BOUND:
                ev += ply
            if ed >= depth and (eb == EXACT or (eb == LOWER and ev >= beta)
                                or (eb == UPPER and ev <= alpha)):
                return ev

        if self.win_scan(code, mine, theirs, sizes, stock, player) is not None:
            return MATE - ply - 1

        opp = 3 - player
        tcells = self.win_scan(code, theirs, mine, sizes, other, opp, True)
        if depth <= 0:
            if tcells and ext < MAX_EXT:    # we face a win-in-one: look at the replies
                depth = 1
                ext += 1
            else:
                val = self.evaluate(code, mine, theirs, sizes, stock, other, player,
                                    tcells.bit_count())
                if entry is None and len(table) < TT_LIMIT:
                    table[key] = (0, val, EXACT, None)
                return val

        moves = self.generate(mine, sizes, stock)
        if not moves:
            if self.allow_moves:
                return -(MATE - ply)
            if not self.generate(theirs, sizes, other):
                return 0
            return -self.search(code, theirs, mine, sizes, other, stock, opp, ply + 1,
                                depth - 1, -beta, -alpha, ext)

        ordered = self.order(moves, pref, tcells, theirs, ply, player)
        alpha0 = alpha
        best = -INF
        best_move = None
        for idx, move in enumerate(ordered):
            r = self.apply(code, mine, theirs, sizes, stock, player, move)
            if r is None:
                v = -(MATE - ply - 1)
            else:
                ccode, cmine, ctheirs, csizes, rem = r
                if (tcells and ply + 1 < self.max_plies and not wins[cmine]
                        and self.win_scan(ccode, ctheirs, cmine, csizes, other, opp) is not None):
                    v = -(MATE - ply - 2)
                elif idx == 0 or alpha <= -INF:
                    v = -self.search(ccode, ctheirs, cmine, csizes, other, rem, opp,
                                     ply + 1, depth - 1, -beta, -alpha, ext)
                else:
                    v = -self.search(ccode, ctheirs, cmine, csizes, other, rem, opp,
                                     ply + 1, depth - 1, -alpha - 1, -alpha, ext)
                    if alpha < v < beta:
                        v = -self.search(ccode, ctheirs, cmine, csizes, other, rem, opp,
                                         ply + 1, depth - 1, -beta, -alpha, ext)
            if v > best:
                best, best_move = v, move
                if v > alpha:
                    alpha = v
                    if alpha >= beta:
                        kl = self.killers.setdefault(ply, [])
                        if move in kl:
                            kl.remove(move)
                        kl.insert(0, move)
                        del kl[2:]
                        h = self.history[player]
                        h[move] = h.get(move, 0) + depth * depth
                        break

        if best <= alpha0:
            bound, best_move = UPPER, None
        elif best >= beta:
            bound = LOWER
        else:
            bound = EXACT
        sv = best
        if sv > MATE_BOUND:
            sv += ply
        elif sv < -MATE_BOUND:
            sv -= ply
        if entry is None:
            if len(table) < TT_LIMIT:
                table[key] = (requested_depth, sv, bound, best_move)
        elif requested_depth >= entry[0]:
            table[key] = (requested_depth, sv, bound, best_move)
        return best

    def has_move(self, mine, sizes, stock):
        targets = self.open_squares & ~(sizes[0] | sizes[1] | sizes[2])
        for size in range(3):
            if targets and (((stock >> (2 * size)) & 3) or
                            (self.allow_moves and mine & sizes[size])):
                return True
            targets |= sizes[size]
        return False

    def root(self, code, mine, theirs, sizes, stock, other, player, ply, depth, moves):
        alpha = -INF
        best_m = None
        opp = 3 - player
        for move in moves:
            if perf_counter() >= self.deadline:
                raise SearchTimeout
            r = self.apply(code, mine, theirs, sizes, stock, player, move)
            if r is None:
                v = -(MATE - ply - 1)
            else:
                ccode, cmine, ctheirs, csizes, rem = r
                v = -self.search(ccode, ctheirs, cmine, csizes, other, rem, opp,
                                 ply + 1, depth - 1, -INF, -alpha, 0)
            if best_m is None or v > alpha:
                alpha, best_m = v, move
        return best_m, alpha

    @staticmethod
    def pos_key(code, stock, other, player):
        return code | (stock << BOARD_BITS) | (other << (BOARD_BITS + 6)) | ((player - 1) << (BOARD_BITS + 12))

    # ------------------------------------------------------------------ driver
    def _think(self, board, reserves, player):
        code, obstacle, mine, theirs, sizes, stocks = self.encode(board, reserves, player)
        rules = (obstacle, constants.WIN_LENGTH, constants.ALLOW_MOVES, constants.MAX_PLIES)
        if getattr(self, "rules", None) != rules:
            self.table.clear()
            self.rules = rules
        self._setup(obstacle)
        stock, other = stocks

        total_res = sum((s & 3) + ((s >> 2) & 3) + (s >> 4) for s in stocks)
        if self.turn_count > 0 and 16 - total_res <= 1:        # a new game on a reused object
            self.turn_count = 0
            self.table.clear()
            self.seen.clear()
            self.history = {1: {}, 2: {}}
        ply = 2 * self.turn_count + player - 1
        self.turn_count += 1

        if len(self.table) > TT_KEEP:
            self.table.clear()
        for h in self.history.values():
            for key in list(h):
                v = h[key] >> 1
                if v:
                    h[key] = v
                else:
                    del h[key]
        self.killers = {}
        self.nodes = 0
        self.completed_depth = 0

        moves = self.generate(mine, sizes, stock)
        if not moves:
            return None
        if len(moves) == 1:
            return self._to_move(moves[0])
        win = self.win_scan(code, mine, theirs, sizes, stock, player)
        if win is not None:
            return self._to_move(win)

        tcells = self.win_scan(code, theirs, mine, sizes, other, 3 - player, True)
        moves = self.order(moves, None, tcells, theirs, ply, player)
        # Prefer safe moves, then less familiar positions, without changing scores.
        safe = []
        for move in moves:
            r = self.apply(code, mine, theirs, sizes, stock, player, move)
            if r is not None:
                c, m, t, z, rem = r
                if (self.active_wins[m] or ply + 1 >= self.max_plies or
                    self.win_scan(c, t, m, z, other, 3 - player) is None):
                    safe.append(move)
        if safe:
            moves = safe
        def visits(move):
            r = self.apply(code, mine, theirs, sizes, stock, player, move)
            return self.seen.get(self.pos_key(r[0], other, r[4], 3-player), 0) if r else 0
        moves.sort(key=visits)
        best = moves[0]
        max_depth = min(40, self.max_plies - ply)
        for depth in range(1, max_depth + 1):
            self.root_best = None
            try:
                move, score = self.root(code, mine, theirs, sizes, stock, other, player,
                                        ply, depth, moves)
            except SearchTimeout:
                break
            best = move
            self.completed_depth = depth
            self.last_score = score
            moves.remove(move)
            moves.insert(0, move)
            if abs(score) >= MATE_BOUND:
                break
        self.last_nodes = self.nodes

        r = self.apply(code, mine, theirs, sizes, stock, player, best)
        if r is not None:
            k = self.pos_key(r[0], other, r[4], 3 - player)
            self.seen[k] = self.seen.get(k, 0) + 1
        return self._to_move(best)

    def _to_move(self, m):
        src, dest, size = m
        return Move(None if src < 0 else self.cells[src], self.cells[dest], size)

    def step(self, board, reserves, player, opponent):
        self.deadline = perf_counter() + TIME_BUDGET
        move = self._think(board, reserves, player)
        if move is not None and check_move_validity(board, reserves, player, move):
            return move
        return random_move(board, reserves, player)
