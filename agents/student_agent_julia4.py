"""Student agent: edit ONLY this file."""

import time

from agents.agent import Agent
from helpers import get_valid_moves, execute_move, check_winner, copy_state, top_view, LINES
from store import register_agent
import constants


MATE_SCORE = 1_000_000.0
INFINITY = float("inf")
PVS_EPSILON = 1e-4


class _SearchTimeout(Exception):
    """Raised to abandon an incomplete iterative-deepening iteration."""


@register_agent("student_agent_julia4")  # do not change this string
class StudentAgent(Agent):
    """Time-managed Goblet Gobblers player.

    Search: iterative-deepening Principal Variation Search (PVS),
    alpha-beta bounds, a transposition table, move ordering, conservative
    late-move reductions, and a small threat-resolution quiescence search.
    """

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.turn_count = 0
        self._deadline = 0.0
        self._nodes = 0
        self._completed_depth = 0
        self._tt = {}
        self._killers = {}
        self._history = {}

    # ------------------------------------------------------------------
    # Small helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _move_key(side, move):
        return (int(side), move.src, move.dest, int(move.size))

    @staticmethod
    def _revealed_owner(board, r, c, size):
        """Owner exposed after lifting the top piece at (r,c)."""
        for s in range(int(size) - 1, -1, -1):
            owner = int(board[r, c, s])
            if owner in (1, 2):
                return owner
        return int(constants.EMPTY)

    def _check_time(self, force=False):
        if force or (self._nodes & 63) == 0:
            if time.perf_counter() >= self._deadline:
                raise _SearchTimeout

    def _winner_from_owners(self, owners, last_mover):
        """Same priority as helpers.check_winner, but on an already-built view."""
        opponent = 3 - int(last_mover)
        for line in LINES[int(constants.WIN_LENGTH)]:
            if all(int(owners[r, c]) == opponent for r, c in line):
                return opponent
        for line in LINES[int(constants.WIN_LENGTH)]:
            if all(int(owners[r, c]) == int(last_mover) for r, c in line):
                return int(last_mover)
        return 0

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def _line_completion_factor(self, board, reserves, owners, sizes, line, side, base_board_supply):
        """Estimate whether side can fill/cover every non-side square in line.

        Each target consumes a distinct piece. Larger enemy pieces need a
        strictly larger friendly piece. `base_board_supply` is precomputed
        once per position, then adjusted to avoid moving a line anchor unless
        a friendly piece would remain visible underneath it.
        """
        board_supply = list(base_board_supply[side])
        for r, c in line:
            if int(owners[r, c]) == side:
                size = int(sizes[r, c])
                revealed = self._revealed_owner(board, r, c, size)
                # Opponent-revealing sources were excluded from the base
                # supply already; only subtract sources that were counted.
                if revealed not in (side, 3 - side):
                    board_supply[size] -= 1

        targets = []
        for r, c in line:
            owner = int(owners[r, c])
            if owner == side:
                continue
            if owner == constants.OBSTACLE:
                return 0.0
            if owner == constants.EMPTY:
                targets.append((0, False))
            else:
                targets.append((int(sizes[r, c]) + 1, True))

        if any(required > 2 for required, _ in targets):
            return 0.0

        targets.sort(key=lambda item: item[0], reverse=True)
        reserve_supply = [max(0, int(reserves[side, s])) for s in range(3)]
        factor = 1.0
        for required, is_gobble in targets:
            chosen_size = -1
            from_board = False
            # Prefer reserve pieces to moving a board piece of equal size.
            for size in range(required, 3):
                if reserve_supply[size] > 0:
                    reserve_supply[size] -= 1
                    chosen_size = size
                    break
                if board_supply[size] > 0:
                    board_supply[size] -= 1
                    chosen_size = size
                    from_board = True
                    break
            if chosen_size < 0:
                return 0.0
            if from_board:
                factor *= 0.78
            if is_gobble:
                factor *= 0.52
        return factor

    def evaluate(self, board, player, opponent, reserves):
        """Return a score from `player`'s perspective; larger is better."""
        owners, sizes = top_view(board)
        board_size = int(constants.BOARD_SIZE)
        win_length = int(constants.WIN_LENGTH)
        score = 0.0

        # Light material/control and reserve-flexibility terms. The line
        # evaluator below remains the dominant positional signal.
        board_values = (0.28, 0.42, 0.58)
        reserve_values = (0.36, 0.68, 1.05)
        for r in range(board_size):
            for c in range(board_size):
                owner = int(owners[r, c])
                if owner not in (1, 2):
                    continue
                size = int(sizes[r, c])
                sign = 1.0 if owner == player else -1.0
                score += sign * board_values[size]
                # A buried piece is a possible future revealed asset, but is
                # much less valuable than a piece that currently controls a cell.
                for lower in range(size):
                    if int(board[r, c, lower]) in (1, 2):
                        buried_owner = int(board[r, c, lower])
                        score += (0.07 if buried_owner == player else -0.07)

        for size in range(3):
            reserve_diff = int(reserves[player, size]) - int(reserves[opponent, size])
            score += reserve_diff * reserve_values[size]

        # Count usable board sources once per side. A top piece sitting over
        # an enemy is excluded as a potential source because lifting it may
        # reveal a dangerous opponent piece; tactical checks handle that case.
        base_board_supply = {1: [0, 0, 0], 2: [0, 0, 0]}
        if bool(constants.ALLOW_MOVES):
            for r in range(board_size):
                for c in range(board_size):
                    owner = int(owners[r, c])
                    if owner not in (1, 2):
                        continue
                    size = int(sizes[r, c])
                    revealed = self._revealed_owner(board, r, c, size)
                    if revealed != 3 - owner:
                        base_board_supply[owner][size] += 1

        if win_length == 4:
            line_weights = (0.0, 1.4, 9.0, 72.0)
        else:
            line_weights = (0.0, 9.0, 72.0)

        fork_targets = {1: set(), 2: set()}
        for line in LINES[win_length]:
            blocked = False
            counts = {1: 0, 2: 0}
            for r, c in line:
                owner = int(owners[r, c])
                if owner == constants.OBSTACLE:
                    blocked = True
                    break
                if owner in (1, 2):
                    counts[owner] += 1
            if blocked:
                continue

            for side, sign in ((player, 1.0), (opponent, -1.0)):
                own_count = counts[side]
                if own_count <= 0 or own_count >= win_length:
                    continue
                factor = self._line_completion_factor(
                    board, reserves, owners, sizes, line, side,
                    base_board_supply
                )
                if factor <= 0.0:
                    continue
                score += sign * line_weights[own_count] * factor

                if own_count == win_length - 1:
                    for r, c in line:
                        if int(owners[r, c]) != side:
                            fork_targets[side].add((r, c))
                            break

        # Distinct winning targets create a fork: one defensive action may
        # not be enough. The bonus is intentionally below a proven win.
        for side, sign in ((player, 1.0), (opponent, -1.0)):
            n_targets = len(fork_targets[side])
            if n_targets > 1:
                score += sign * 13.0 * (n_targets - 1)

        return score

    # ------------------------------------------------------------------
    # Move ordering
    # ------------------------------------------------------------------
    def _move_order_score(self, board, owners, side, move):
        opponent = 3 - side
        view = owners.copy()
        dr, dc = move.dest
        destination_owner = int(owners[dr, dc])
        view[dr, dc] = side

        revealed = constants.EMPTY
        if move.src is not None:
            sr, sc = move.src
            revealed = self._revealed_owner(board, sr, sc, move.size)
            view[sr, sc] = revealed

        winner = self._winner_from_owners(view, side)
        if winner == side:
            return 10_000_000.0
        if winner == opponent:
            return -10_000_000.0

        # Fast ordering heuristic: reward line progress and gobbling, but
        # defer to exact terminal checks in the search itself.
        weights = (0.0, 1.5, 9.0, 65.0)
        score = 0.0
        for line in LINES[int(constants.WIN_LENGTH)]:
            mine = 0
            theirs = 0
            blocked = False
            for r, c in line:
                cell_owner = int(view[r, c])
                if cell_owner == constants.OBSTACLE:
                    blocked = True
                    break
                if cell_owner == side:
                    mine += 1
                elif cell_owner == opponent:
                    theirs += 1
            if not blocked:
                if mine < len(weights):
                    score += weights[mine]
                if theirs < len(weights):
                    score -= weights[theirs]

        if destination_owner == opponent:
            score += 7.0  # cover an opposing piece
        elif destination_owner == side:
            score += 0.5  # a defensive own-stack move
        if revealed == opponent:
            score -= 3.0
        score += 0.12 * int(move.size)
        return score

    def _is_quiet(self, board, owners, side, move, threat_cells):
        """Conservative LMR eligibility: only low-risk empty-square moves."""
        dr, dc = move.dest
        if int(owners[dr, dc]) != constants.EMPTY:
            return False
        if (dr, dc) in threat_cells:
            return False
        if int(move.size) >= 2:  # never reduce large-piece moves
            return False
        if move.src is not None:
            sr, sc = move.src
            if (sr, sc) in threat_cells:
                return False
            if self._revealed_owner(board, sr, sc, move.size) == 3 - side:
                return False
        return True

    def _threat_cells(self, owners):
        """Cells participating in a line with at least two pieces of a colour."""
        cells = set()
        for line in LINES[int(constants.WIN_LENGTH)]:
            counts = {1: 0, 2: 0}
            valid = True
            for r, c in line:
                owner = int(owners[r, c])
                if owner == constants.OBSTACLE:
                    valid = False
                    break
                if owner in (1, 2):
                    counts[owner] += 1
            if valid and (counts[1] >= 2 or counts[2] >= 2):
                cells.update(line)
        return cells

    def _ordered_moves(self, board, side, moves, ply, tt_move=None):
        owners, _ = top_view(board)
        threat_cells = self._threat_cells(owners)
        killers = self._killers.get(ply, ())
        scored = []
        for index, move in enumerate(moves):
            if (index & 15) == 0:
                self._check_time(force=True)
            signature = self._move_key(side, move)
            score = self._move_order_score(board, owners, side, move)
            score += self._history.get(signature, 0)
            if move == tt_move:
                score += 20_000_000.0
            elif signature in killers:
                score += 100_000.0 if killers and signature == killers[0] else 50_000.0
            scored.append((score, move))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in scored], threat_cells

    def _remember_cutoff(self, side, move, ply, depth, quiet):
        if not quiet:
            return
        signature = self._move_key(side, move)
        old = list(self._killers.get(ply, ()))
        if signature not in old:
            old.insert(0, signature)
            self._killers[ply] = tuple(old[:2])
        self._history[signature] = min(
            50_000, self._history.get(signature, 0) + depth * depth
        )

    # ------------------------------------------------------------------
    # Tactical leaf extension
    # ------------------------------------------------------------------
    def _has_near_win(self, board, reserves, owners, sizes, side):
        """Cheap prefilter for a possible one-move win by `side`.

        This is intentionally permissive: an exact legal-move scan follows
        whenever it reports a candidate. The prefilter avoids scanning every
        legal action at almost every quiet leaf.
        """
        max_size = -1
        for size in range(3):
            if int(reserves[side, size]) > 0:
                max_size = size
        for r in range(int(constants.BOARD_SIZE)):
            for c in range(int(constants.BOARD_SIZE)):
                if int(owners[r, c]) == side:
                    max_size = max(max_size, int(sizes[r, c]))
        if max_size < 0:
            return False

        win_length = int(constants.WIN_LENGTH)
        for line in LINES[win_length]:
            own_count = 0
            target = None
            blocked = False
            for r, c in line:
                owner = int(owners[r, c])
                if owner == constants.OBSTACLE:
                    blocked = True
                    break
                if owner == side:
                    own_count += 1
                else:
                    if target is not None:
                        target = None
                        break
                    target = (owner, int(sizes[r, c]))
            if blocked or own_count != win_length - 1 or target is None:
                continue
            target_owner, target_size = target
            required = 0 if target_owner == constants.EMPTY else target_size + 1
            if required <= max_size:
                return True
        return False

    def _immediate_status(self, board, reserves, side, moves=None):
        """Return 1 if side can win now, -1 if it has no moves, else 0."""
        if moves is None:
            moves = get_valid_moves(board, reserves, side)
        if not moves:
            return -1 if bool(constants.ALLOW_MOVES) else 0
        for index, move in enumerate(moves):
            if (index & 15) == 0:
                self._check_time(force=True)
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, side, move)
            if check_winner(next_board, side) == side:
                return 1
        return 0

    def _quiescence_defense(self, board, reserves, side, moves, alpha, beta, ply):
        """Resolve one-ply opponent win threats before using a static score."""
        opponent = 3 - side
        ordered, _ = self._ordered_moves(board, side, moves, ply)
        best = -INFINITY

        for move in ordered:
            self._check_time(force=True)
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, side, move)
            winner = check_winner(next_board, side)
            if winner == side:
                value = MATE_SCORE - (ply + 1)
            elif winner == opponent:
                value = -MATE_SCORE + (ply + 1)
            else:
                opponent_moves = get_valid_moves(next_board, next_reserves, opponent)
                if not opponent_moves:
                    opponent_status = -1
                else:
                    next_owners, next_sizes = top_view(next_board)
                    if self._has_near_win(
                        next_board, next_reserves, next_owners, next_sizes, opponent
                    ):
                        opponent_status = self._immediate_status(
                            next_board, next_reserves, opponent, opponent_moves
                        )
                    else:
                        opponent_status = 0
                if opponent_status == 1:
                    value = -MATE_SCORE + (ply + 2)
                elif opponent_status == -1:
                    value = MATE_SCORE - (ply + 2)
                else:
                    value = self.evaluate(next_board, side, opponent, next_reserves)

            if value > best:
                best = value
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        return best

    def _quiescence(self, board, reserves, side, moves, alpha, beta, ply):
        opponent = 3 - side
        owners, sizes = top_view(board)
        own_near = self._has_near_win(board, reserves, owners, sizes, side)
        opponent_near = self._has_near_win(board, reserves, owners, sizes, opponent)

        # Most leaves are quiet. Do no expensive tactical move generation
        # unless a near-complete line exists for one of the players.
        if not own_near and not opponent_near:
            return self.evaluate(board, side, opponent, reserves)

        if own_near:
            own_status = self._immediate_status(board, reserves, side, moves)
            if own_status == 1:
                return MATE_SCORE - (ply + 1)

        if opponent_near:
            opponent_status = self._immediate_status(board, reserves, opponent)
            if opponent_status == 1:
                return self._quiescence_defense(
                    board, reserves, side, moves, alpha, beta, ply
                )

        return self.evaluate(board, side, opponent, reserves)

    # ------------------------------------------------------------------
    # Principal Variation Search / alpha-beta
    # ------------------------------------------------------------------
    def _tt_key(self, board, reserves, side, ply):
        # The official rules have no repetition draw. Include remaining plies
        # because the 100-ply cap and mate-distance scores are ply-sensitive.
        remaining = max(0, min(255, int(constants.MAX_PLIES) - int(ply)))
        return board.tobytes() + reserves.tobytes() + bytes((int(side), remaining))

    def _search(self, board, reserves, side, depth, alpha, beta, ply):
        self._nodes += 1
        if (self._nodes & 63) == 0:
            self._check_time()

        if ply >= int(constants.MAX_PLIES):
            return 0.0

        moves = get_valid_moves(board, reserves, side)
        if not moves:
            return (-MATE_SCORE + ply) if bool(constants.ALLOW_MOVES) else 0.0

        if depth <= 0:
            return self._quiescence(board, reserves, side, moves, alpha, beta, ply)

        alpha_original = alpha
        beta_original = beta
        key = self._tt_key(board, reserves, side, ply)
        tt_move = None
        entry = self._tt.get(key)
        if entry is not None:
            entry_depth, flag, entry_value, entry_move = entry
            tt_move = entry_move
            if entry_depth >= depth:
                if flag == 0:  # exact
                    return entry_value
                if flag == 1:  # lower bound
                    alpha = max(alpha, entry_value)
                elif flag == -1:  # upper bound
                    beta = min(beta, entry_value)
                if alpha >= beta:
                    return entry_value

        ordered, threat_cells = self._ordered_moves(
            board, side, moves, ply, tt_move=tt_move
        )
        owners, _ = top_view(board)
        best_value = -INFINITY
        best_move = None
        opponent = 3 - side
        selective = False

        for index, move in enumerate(ordered):
            self._check_time()
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, side, move)
            winner = check_winner(next_board, side)

            if winner == side:
                value = MATE_SCORE - (ply + 1)
            elif winner == opponent:
                value = -MATE_SCORE + (ply + 1)
            else:
                quiet = self._is_quiet(board, owners, side, move, threat_cells)
                reduction = 1 if depth >= 4 and index >= 9 and quiet else 0

                if index == 0:
                    value = -self._search(
                        next_board, next_reserves, opponent, depth - 1,
                        -beta, -alpha, ply + 1
                    )
                else:
                    child_depth = depth - 1 - reduction
                    value = -self._search(
                        next_board, next_reserves, opponent, child_depth,
                        -alpha - PVS_EPSILON, -alpha, ply + 1
                    )
                    if reduction and value <= alpha:
                        # A reduced fail-low is a selective result, not a
                        # full-depth bound suitable for a deep TT cutoff.
                        selective = True
                    if value > alpha and reduction:
                        value = -self._search(
                            next_board, next_reserves, opponent, depth - 1,
                            -alpha - PVS_EPSILON, -alpha, ply + 1
                        )
                    if value > alpha and value < beta:
                        value = -self._search(
                            next_board, next_reserves, opponent, depth - 1,
                            -beta, -alpha, ply + 1
                        )

            if value > best_value:
                best_value = value
                best_move = move
            if value > alpha:
                alpha = value
            if alpha >= beta:
                self._remember_cutoff(side, move, ply, depth, quiet if winner == 0 else False)
                break

        if best_value <= alpha_original:
            flag = -1  # upper bound
        elif best_value >= beta_original:
            flag = 1   # lower bound
        else:
            flag = 0   # exact

        stored_depth = max(1, depth - 2) if selective and depth > 2 else depth
        if len(self._tt) >= 80_000:
            self._tt.clear()
        self._tt[key] = (stored_depth, flag, best_value, best_move)
        return best_value

    # ------------------------------------------------------------------
    # Root search and iterative deepening
    # ------------------------------------------------------------------
    def _root_search(self, root_records, side, depth, alpha, beta, ply, preferred):
        opponent = 3 - side
        ordered_records = sorted(
            root_records,
            key=lambda rec: (
                rec[0] == preferred,
                rec[1] + self._history.get(self._move_key(side, rec[0]), 0),
            ),
            reverse=True,
        )

        best_move = ordered_records[0][0]
        best_value = -INFINITY
        for index, (move, order_score, child_board, child_reserves) in enumerate(ordered_records):
            self._check_time(force=True)
            if index == 0:
                value = -self._search(
                    child_board, child_reserves, opponent, depth - 1,
                    -beta, -alpha, ply + 1
                )
            else:
                value = -self._search(
                    child_board, child_reserves, opponent, depth - 1,
                    -alpha - PVS_EPSILON, -alpha, ply + 1
                )
                if value > alpha and value < beta:
                    value = -self._search(
                        child_board, child_reserves, opponent, depth - 1,
                        -beta, -alpha, ply + 1
                    )

            if value > best_value:
                best_value = value
                best_move = move
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break
        return best_move, best_value

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        step_limit = float(getattr(constants, "STEP_TIME_LIMIT", 2.0))
        # Leave more than the requested safety margin for returning to the
        # referee. A depth iteration is abandoned immediately at this deadline.
        self._deadline = start + max(0.05, step_limit - 0.25)
        self._nodes = 0
        self._completed_depth = 0
        # Keep search knowledge between turns in the same game. The TT key
        # includes the exact position, side to move, and remaining ply count.
        if len(self._tt) > 80_000:
            self._tt.clear()

        current_ply = 2 * self.turn_count + (int(player) - 1)
        self.turn_count += 1

        legal_moves = get_valid_moves(board, reserves, player)
        if not legal_moves:
            return None

        # Build root children once. This both detects immediate wins and
        # supplies a legal fallback before deeper search starts.
        root_records = []
        losing_moves = []
        owners, _ = top_view(board)
        try:
            for index, move in enumerate(legal_moves):
                if (index & 7) == 0:
                    self._check_time(force=True)
                child_board, child_reserves = copy_state(board, reserves)
                execute_move(child_board, child_reserves, player, move)
                winner = check_winner(child_board, player)
                if winner == player:
                    return move
                if winner == opponent:
                    losing_moves.append(move)
                    continue
                order_score = self._move_order_score(board, owners, player, move)
                root_records.append((move, order_score, child_board, child_reserves))
        except _SearchTimeout:
            # If time is extremely tight, return a legal action already known
            # not to be an immediate loss where possible.
            return root_records[0][0] if root_records else legal_moves[0]

        if not root_records:
            # Every legal action reveals or creates an opponent win.
            return losing_moves[0] if losing_moves else legal_moves[0]

        root_records.sort(key=lambda rec: rec[1], reverse=True)
        best_move = root_records[0][0]
        previous_score = 0.0

        # No fixed shallow depth cap: complete depth 1, 2, 3, ... until the
        # deadline. Keep only the move from the last fully completed search.
        depth = 1
        max_depth = max(1, int(constants.MAX_PLIES) - int(current_ply))
        while depth <= max_depth:
            try:
                if depth == 1:
                    alpha, beta = -INFINITY, INFINITY
                else:
                    window = max(24.0, abs(previous_score) * 0.08)
                    alpha = previous_score - window
                    beta = previous_score + window

                while True:
                    iteration_move, iteration_score = self._root_search(
                        root_records, player, depth, alpha, beta,
                        current_ply, best_move
                    )
                    if iteration_score <= alpha and alpha != -INFINITY:
                        window *= 2.0
                        alpha = previous_score - window
                        beta = previous_score + window
                        continue
                    if iteration_score >= beta and beta != INFINITY:
                        window *= 2.0
                        alpha = previous_score - window
                        beta = previous_score + window
                        continue
                    break

                best_move = iteration_move
                previous_score = iteration_score
                self._completed_depth = depth
                depth += 1
            except _SearchTimeout:
                break

        return best_move

