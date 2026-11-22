"""Student agent: edit ONLY this file."""

from math import inf
import time

from agents.agent import Agent
from helpers import (
    get_valid_moves,
    execute_move,
    check_winner,
    copy_state,
    top_view,
    LINES,
)
from store import register_agent
import constants


MATE_SCORE = 100000.0


class _SearchTimeout(Exception):
    """Internal exception used to stop an incomplete iterative-deepening pass."""


@register_agent("student_agent_julia2")  # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.turn_count = 0
        self._deadline = 0.0
        self._nodes = 0
        self._completed_depth = 0
        self._tt = {}

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    @staticmethod
    def _revealed_owner(board, r, c, top_size):
        """Return the owner exposed if the current top piece is lifted."""
        for size in range(int(top_size) - 1, -1, -1):
            owner = int(board[r, c, size])
            if owner in (1, 2):
                return owner
        return constants.EMPTY

    def evaluate(self, board, player, opponent, reserves):
        """Return a static score from `player`'s perspective.

        The score combines viable winning-line potential, active-piece
        flexibility, reserve flexibility, and a small bonus for suppressing
        an opponent piece with a covering piece. Terminal outcomes are handled
        separately by the search and are never approximated here.
        """
        owners, top_sizes = top_view(board)
        win_length = int(constants.WIN_LENGTH)
        lines = LINES[win_length]
        allow_moves = bool(constants.ALLOW_MOVES)

        # Count currently movable top pieces by owner and size.
        top_counts = {1: [0, 0, 0], 2: [0, 0, 0]}
        score = 0.0
        top_piece_values = (0.18, 0.42, 0.78)
        reserve_values = (0.24, 0.48, 0.82)

        for r in range(constants.BOARD_SIZE):
            for c in range(constants.BOARD_SIZE):
                owner = int(owners[r, c])
                if owner not in (1, 2):
                    continue
                size = int(top_sizes[r, c])
                top_counts[owner][size] += 1
                if owner == player:
                    score += top_piece_values[size]
                else:
                    score -= top_piece_values[size]

                # A top piece currently suppressing an opponent piece is a
                # useful, but not permanent, positional resource.
                for lower_size in range(size):
                    buried_owner = int(board[r, c, lower_size])
                    if buried_owner in (1, 2) and buried_owner != owner:
                        score += 0.20 if owner == player else -0.20

        # Unused pieces are flexibility, not ordinary material: all players
        # started with the same inventory, and pieces never leave the game.
        for size in range(constants.NUM_SIZES):
            diff = int(reserves[player, size]) - int(reserves[opponent, size])
            score += diff * reserve_values[size]

        # Nonlinear line values. A three-piece line is much more urgent than
        # a two-piece line, but only if every remaining square is attainable.
        if win_length == 4:
            line_weights = (0.0, 1.8, 13.0, 78.0, MATE_SCORE)
        else:
            line_weights = (0.0, 12.0, 78.0, MATE_SCORE)

        near_targets = {1: set(), 2: set()}

        for line in lines:
            line_owners = []
            line_sizes = []
            line_counts = {1: 0, 2: 0}
            line_size_counts = {1: [0, 0, 0], 2: [0, 0, 0]}
            line_replacement_sources = {1: [0, 0, 0], 2: [0, 0, 0]}
            blocked = False

            for r, c in line:
                owner = int(owners[r, c])
                size = int(top_sizes[r, c])
                if owner == constants.OBSTACLE:
                    blocked = True
                    break
                line_owners.append(owner)
                line_sizes.append(size)
                if owner in (1, 2):
                    line_counts[owner] += 1
                    line_size_counts[owner][size] += 1
                    # A top piece can be moved without losing this line square
                    # when it reveals another piece of the same colour below.
                    if self._revealed_owner(board, r, c, size) == owner:
                        line_replacement_sources[owner][size] += 1

            if blocked:
                continue

            for side, sign in ((player, 1.0), (opponent, -1.0)):
                own_count = line_counts[side]
                if own_count <= 0 or own_count >= win_length:
                    continue

                # Each non-owned square must be fillable by a distinct piece.
                # Reserve pieces and top pieces outside this line can supply
                # those moves. A piece in the line is not counted as a source,
                # since moving it would abandon one of the line's own squares.
                supply = []
                for size in range(constants.NUM_SIZES):
                    reserve_count = max(0, int(reserves[side, size]))
                    supply.extend([(size, False)] * reserve_count)
                    if allow_moves:
                        movable_count = max(
                            0, top_counts[side][size] - line_size_counts[side][size]
                        ) + line_replacement_sources[side][size]
                        supply.extend([(size, True)] * movable_count)
                # Allocate scarce large pieces to the hardest target first,
                # while preferring a reserve piece over moving a board piece
                # when both can perform the same job.
                supply.sort(key=lambda token: (token[0], token[1]))

                targets = []
                for owner, size in zip(line_owners, line_sizes):
                    if owner == side:
                        continue
                    required_size = 0 if owner == constants.EMPTY else size + 1
                    if required_size >= 3:
                        targets.append((required_size, owner, size))
                    else:
                        targets.append((required_size, owner, size))

                # Match the hardest-to-cover cells first, so one large piece
                # cannot be mistakenly counted as covering several squares.
                targets.sort(key=lambda item: item[0], reverse=True)
                access = 1.0
                feasible = True
                for required_size, owner, old_size in targets:
                    chosen_index = -1
                    for i, token in enumerate(supply):
                        if token[0] >= required_size:
                            chosen_index = i
                            break
                    if chosen_index < 0:
                        feasible = False
                        break
                    used_size, moved_from_board = supply.pop(chosen_index)
                    if owner == constants.EMPTY:
                        # A reserve placement is easiest; moving a board piece
                        # costs a little flexibility elsewhere.
                        if moved_from_board:
                            access *= 0.86
                    else:
                        # Gobbling is possible, but costs a larger resource and
                        # is less reliable than filling an empty square.
                        if used_size == old_size + 1:
                            access *= 0.54
                        else:
                            access *= 0.36

                if not feasible:
                    continue

                line_value = line_weights[own_count] * access
                score += sign * line_value

                if own_count == win_length - 1:
                    # A threat's target is the single square not yet owned.
                    for r, c in line:
                        if int(owners[r, c]) != side:
                            near_targets[side].add((r, c))
                            break

        # Two distinct immediate-line targets create a fork: one move cannot
        # occupy both. The bonus is deliberately smaller than the line scores.
        for side, sign in ((player, 1.0), (opponent, -1.0)):
            distinct_threats = len(near_targets[side])
            if distinct_threats > 1:
                score += sign * 15.0 * (distinct_threats - 1)

        return score

    # ------------------------------------------------------------------
    # Tactical horizon detection
    # ------------------------------------------------------------------
    def _has_near_win(self, board, reserves, side):
        """Cheaply detect whether `side` has a viable (WIN_LENGTH-1) line."""
        owners, top_sizes = top_view(board)
        win_length = int(constants.WIN_LENGTH)
        allow_moves = bool(constants.ALLOW_MOVES)
        top_counts = {1: [0, 0, 0], 2: [0, 0, 0]}

        for r in range(constants.BOARD_SIZE):
            for c in range(constants.BOARD_SIZE):
                owner = int(owners[r, c])
                if owner in (1, 2):
                    top_counts[owner][int(top_sizes[r, c])] += 1

        for line in LINES[win_length]:
            own_count = 0
            line_piece_counts = [0, 0, 0]
            replacement_sources = [0, 0, 0]
            missing = None
            has_obstacle = False
            for r, c in line:
                owner = int(owners[r, c])
                if owner == constants.OBSTACLE:
                    has_obstacle = True
                    break
                if owner == side:
                    own_count += 1
                    size = int(top_sizes[r, c])
                    line_piece_counts[size] += 1
                    if self._revealed_owner(board, r, c, size) == side:
                        replacement_sources[size] += 1
                else:
                    missing = (r, c, owner, int(top_sizes[r, c]))
            if has_obstacle or own_count != win_length - 1 or missing is None:
                continue

            _, _, target_owner, target_size = missing
            required_size = 0 if target_owner == constants.EMPTY else target_size + 1
            if required_size >= 3:
                continue

            for size in range(required_size, 3):
                available = int(reserves[side, size])
                if allow_moves:
                    available += (
                        top_counts[side][size] - line_piece_counts[size]
                        + replacement_sources[size]
                    )
                if available > 0:
                    return True
        return False

    def _has_immediate_win(self, board, reserves, side, moves):
        """Exactly test candidate moves when a near-winning line exists."""
        for index, move in enumerate(moves):
            if (index & 7) == 0:
                self._check_time()
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, side, move)
            if check_winner(next_board, side) == side:
                return True
        return False

    # ------------------------------------------------------------------
    # Search support
    # ------------------------------------------------------------------
    def _check_time(self):
        if time.perf_counter() >= self._deadline:
            raise _SearchTimeout

    def _tt_key(self, board, reserves, side, ply):
        # Include absolute ply because the 100-ply draw rule and mate-distance
        # scores make otherwise identical positions slightly different.
        return board.tobytes() + reserves.tobytes() + bytes((int(side), int(ply) & 255))

    def _ordered_moves(self, board, side, moves, preferred_move=None):
        """Order moves cheaply using the visible board after each action.

        Unlike static-scoring every child, this does not copy the numpy board,
        decrement reserves, or call the full evaluator for every candidate.
        The real child state is still produced and checked when it is searched.
        """
        opponent = 3 - side
        owners, _ = top_view(board)
        win_length = int(constants.WIN_LENGTH)
        line_weights = (0.0, 1.5, 10.0, 62.0, 0.0)
        scored = []

        for index, move in enumerate(moves):
            if (index & 15) == 0:
                self._check_time()
            view = owners.copy()
            dr, dc = move.dest
            view[dr, dc] = side

            # A board move also exposes the next piece in its source stack.
            if move.src is not None:
                sr, sc = move.src
                revealed = constants.EMPTY
                for lower_size in range(int(move.size) - 1, -1, -1):
                    lower_owner = int(board[sr, sc, lower_size])
                    if lower_owner in (1, 2):
                        revealed = lower_owner
                        break
                view[sr, sc] = revealed

            score = 0.0
            opponent_line = False
            own_line = False
            for line in LINES[win_length]:
                mine = 0
                theirs = 0
                blocked = False
                for r, c in line:
                    owner = int(view[r, c])
                    if owner == constants.OBSTACLE:
                        blocked = True
                        break
                    if owner == side:
                        mine += 1
                    elif owner == opponent:
                        theirs += 1
                if blocked:
                    continue
                if theirs == win_length:
                    opponent_line = True
                if mine == win_length:
                    own_line = True
                if mine < len(line_weights):
                    score += line_weights[mine]
                if theirs < len(line_weights):
                    score -= line_weights[theirs]

            # check_winner gives a revealed opponent line priority over our
            # simultaneous line, so the move ordering must do the same.
            if opponent_line:
                score -= 2.0 * MATE_SCORE
            elif own_line:
                score += 2.0 * MATE_SCORE

            # Small tie-breakers: gobbling an opponent and retaining large
            # pieces tend to be useful, but line tactics dominate these terms.
            if int(owners[dr, dc]) == opponent:
                score += 2.0
            score += 0.15 * int(move.size)
            scored.append((score, move))

        if preferred_move is None:
            scored.sort(key=lambda item: item[0], reverse=True)
        else:
            scored.sort(
                key=lambda item: (item[1] == preferred_move, item[0]),
                reverse=True,
            )
        return [move for _, move in scored]

    def _negamax(self, board, reserves, side, depth, alpha, beta, ply,
                 terminal_winner=0, cached_eval=None, qleft=1):
        self._nodes += 1
        if (self._nodes & 15) == 0:
            self._check_time()

        if terminal_winner:
            if terminal_winner == side:
                return MATE_SCORE - ply
            return -MATE_SCORE + ply

        if ply >= int(constants.MAX_PLIES):
            return 0.0

        moves = get_valid_moves(board, reserves, side)
        if not moves:
            return -MATE_SCORE + ply

        # Quiescence extension: at a nominal leaf, resolve immediate wins and
        # force a defensive move if the opponent has a viable one-move threat.
        if depth <= 0:
            return self._leaf_score(
                board, reserves, side, moves, alpha, beta, ply,
                cached_eval=cached_eval, qleft=qleft,
            )

        original_alpha = alpha
        original_beta = beta
        key = self._tt_key(board, reserves, side, ply)
        preferred_move = None
        entry = self._tt.get(key)
        if entry is not None:
            entry_depth, entry_flag, entry_value, entry_move = entry
            preferred_move = entry_move
            if entry_depth >= depth:
                if entry_flag == 0:       # exact
                    return entry_value
                if entry_flag == 1:       # lower bound
                    alpha = max(alpha, entry_value)
                elif entry_flag == -1:    # upper bound
                    beta = min(beta, entry_value)
                if alpha >= beta:
                    return entry_value

        ordered_moves = self._ordered_moves(
            board, side, moves, preferred_move=preferred_move
        )
        best_value = -inf
        best_move = None
        opponent = 3 - side

        for move in ordered_moves:
            self._check_time()
            next_board, next_reserves = copy_state(board, reserves)
            execute_move(next_board, next_reserves, side, move)
            winner = check_winner(next_board, side)
            if winner == side:
                value = MATE_SCORE - (ply + 1)
            elif winner == opponent:
                value = -MATE_SCORE + (ply + 1)
            else:
                value = -self._negamax(
                    next_board, next_reserves, opponent, depth - 1,
                    -beta, -alpha, ply + 1,
                    terminal_winner=winner,
                    cached_eval=None,
                    qleft=qleft,
                )

            if value > best_value:
                best_value = value
                best_move = move
            if value > alpha:
                alpha = value
            if alpha >= beta:
                break

        if best_value <= original_alpha:
            flag = -1  # upper bound
        elif best_value >= original_beta:
            flag = 1   # lower bound
        else:
            flag = 0   # exact

        if len(self._tt) > 50000:
            self._tt.clear()
        self._tt[key] = (depth, flag, best_value, best_move)
        return best_value

    def _leaf_score(self, board, reserves, side, moves, alpha, beta, ply,
                    cached_eval=None, qleft=1):
        opponent = 3 - side

        # If the side to move can win now, do not let a static score obscure it.
        if self._has_near_win(board, reserves, side):
            if self._has_immediate_win(board, reserves, side, moves):
                return MATE_SCORE - (ply + 1)

        # If the opponent would have an immediate win after being given a turn,
        # search one extra ply so the current player must find a real defence.
        if qleft > 0 and self._has_near_win(board, reserves, opponent):
            ordered_moves = self._ordered_moves(board, side, moves)
            best_value = -inf
            for move in ordered_moves:
                self._check_time()
                next_board, next_reserves = copy_state(board, reserves)
                execute_move(next_board, next_reserves, side, move)
                winner = check_winner(next_board, side)
                if winner == side:
                    value = MATE_SCORE - (ply + 1)
                elif winner == opponent:
                    value = -MATE_SCORE + (ply + 1)
                else:
                    value = -self._negamax(
                        next_board, next_reserves, opponent, 0,
                        -beta, -alpha, ply + 1,
                        terminal_winner=winner,
                        cached_eval=None,
                        qleft=qleft - 1,
                    )
                if value > best_value:
                    best_value = value
                if value > alpha:
                    alpha = value
                if alpha >= beta:
                    break
            return best_value

        if cached_eval is not None:
            return cached_eval
        return self.evaluate(board, side, opponent, reserves)

    # ------------------------------------------------------------------
    # Public agent interface
    # ------------------------------------------------------------------
    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        # Leave a 0.25-second margin under the referee's two-second limit.
        step_limit = float(getattr(constants, "STEP_TIME_LIMIT", 2.0))
        self._deadline = start + max(0.02, step_limit - 0.25)
        self._nodes = 0
        self._completed_depth = 0
        self._tt = {}

        current_ply = 2 * self.turn_count + (int(player) - 1)
        self.turn_count += 1

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return None

        # Always retain a legal fallback in case the clock expires during
        # root ordering or a later iterative-deepening pass.
        best_move = moves[0]
        best_static_score = -inf
        root_safe = []
        root_losing = []

        try:
            for index, move in enumerate(moves):
                if (index & 7) == 0:
                    self._check_time()
                next_board, next_reserves = copy_state(board, reserves)
                execute_move(next_board, next_reserves, player, move)
                winner = check_winner(next_board, player)

                if winner == player:
                    return move

                if winner == opponent:
                    root_losing.append(( -MATE_SCORE, move, next_board, next_reserves, winner))
                    continue

                static_score = self.evaluate(
                    next_board, player, opponent, next_reserves
                )
                root_safe.append((static_score, move, next_board, next_reserves, winner))
                if static_score > best_static_score:
                    best_static_score = static_score
                    best_move = move
        except _SearchTimeout:
            # A complete root list is preferable, but the best evaluated legal
            # non-suicidal move found so far is still a safe response.
            return best_move

        if not root_safe:
            # Every legal move immediately awards the opponent a line. There
            # is no continuation worth spending the remaining clock on.
            return root_losing[0][1] if root_losing else best_move
        root_records = root_safe
        root_records.sort(key=lambda item: item[0], reverse=True)
        best_move = root_records[0][1]

        # Iterative deepening retains the last fully completed result. Search
        # depth is measured in plies, including our root move.
        max_depth = 5 if len(root_records) <= 55 else 4
        for depth in range(1, max_depth + 1):
            iteration_best_move = None
            iteration_best_score = -inf
            alpha = -inf
            try:
                # Put the previous iteration's principal move first.
                root_records.sort(
                    key=lambda item: (item[1] == best_move, item[0]),
                    reverse=True,
                )

                for order_score, move, next_board, next_reserves, winner in root_records:
                    self._check_time()
                    if winner == player:
                        value = MATE_SCORE - 1
                    elif winner == opponent:
                        value = -MATE_SCORE + 1
                    else:
                        value = -self._negamax(
                            next_board, next_reserves, opponent, depth - 1,
                            -inf, -alpha, current_ply + 1,
                            terminal_winner=winner,
                            cached_eval=-order_score,
                            qleft=1,
                        )

                    if value > iteration_best_score:
                        iteration_best_score = value
                        iteration_best_move = move
                    if value > alpha:
                        alpha = value

                # Only commit a result when every root move at this depth was
                # considered. Otherwise retain the previous completed depth.
                if iteration_best_move is not None:
                    best_move = iteration_best_move
                    self._completed_depth = depth
            except _SearchTimeout:
                break

        return best_move
