"""Student agent: advanced Minimax agent with Transposition Table, Quiescence Search, and Killer Heuristic."""
from __future__ import annotations
import time
from math import inf
import numpy as np

from agents.agent import Agent
from helpers import (
    get_valid_moves,
    execute_move,
    check_winner,
    copy_state,
    top_view,
    state_key,
    LINES,
    Move,
)
from store import register_agent
import constants
from constants import (
    BOARD_SIZE,
    NUM_SIZES,
    SMALL,
    MEDIUM,
    LARGE,
    EMPTY,
    PLAYER_1,
    PLAYER_2,
    OBSTACLE,
    WIN_LENGTH,
    MAX_PLIES,
    STEP_TIME_LIMIT,
)

WIN_SCORE = 100000

# TT Entry flags
FLAG_EXACT = 0
FLAG_LOWERBOUND = 1
FLAG_UPPERBOUND = 2

# Precomputed static cell degree: count of lines passing through each cell (out of 10 for length 4)
STATIC_CELL_DEGREES = (
    (3, 2, 2, 3),
    (2, 3, 3, 2),
    (2, 3, 3, 2),
    (3, 2, 2, 3),
)


@register_agent("student_agent_julia3")
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()
        self.depth = 4
        self.turn_count = 0
        self.time_budget = 1.6  # Safety margin below 2.0s STEP_TIME_LIMIT

        # Advanced search structures
        self.tt: dict[bytes, tuple[int, float, int, Move | None]] = {}  # Transposition Table: key -> (depth, score, flag, best_move)
        self.killer_moves: list[list[Move]] = [[] for _ in range(MAX_PLIES + 10)]  # Killer moves per ply
        self.history_table: dict[tuple[tuple[int, int] | None, tuple[int, int], int], int] = {}  # History heuristic

    def evaluate(self, board: np.ndarray, player: int, opponent: int, reserves: np.ndarray | None = None) -> float:
        """
        Improved evaluation function for Goblet Gobblers.
        
        Evaluates:
        1. Valid winning lines (obstacle-aware, uncontested & mixed lines with coverability analysis).
        2. Immediate tactical threats and forks (multi-threat combinations).
        3. Stack structure: hidden pieces, pinned pieces guarding against uncovering losses, nested friendly pieces.
        4. Reserve piece advantage with strict size differentiation (Large > Medium > Small).
        5. Board territory and piece permanence (uncoverable top Large pieces).
        6. Positional control (obstacle-free line intersections).
        """
        owners, sizes = top_view(board)
        own = owners.tolist()
        sz = sizes.tolist()

        score = 0.0
        p_threats = 0
        o_threats = 0

        # Reserve availability for covering checks
        if reserves is not None:
            p_has_L = reserves[player, LARGE] > 0
            p_has_M = reserves[player, MEDIUM] > 0
            o_has_L = reserves[opponent, LARGE] > 0
            o_has_M = reserves[opponent, MEDIUM] > 0
        else:
            p_has_L = p_has_M = True
            o_has_L = o_has_M = True

        win_len = constants.WIN_LENGTH
        lines = LINES[win_len]

        # -------------------------------------------------------------------------
        # 1. Line Evaluation (Uncontested lines, Mixed lines, Mutual Blocks)
        # -------------------------------------------------------------------------
        for line in lines:
            p_c = 0
            o_c = 0
            p_has_large = False
            o_has_large = False
            p_max_size = -1
            o_max_size = -1
            has_obs = False

            for r, c in line:
                cell_owner = own[r][c]
                cell_size = sz[r][c]

                if cell_owner == OBSTACLE:
                    has_obs = True
                    break
                elif cell_owner == player:
                    p_c += 1
                    if cell_size == LARGE:
                        p_has_large = True
                    if cell_size > p_max_size:
                        p_max_size = cell_size
                elif cell_owner == opponent:
                    o_c += 1
                    if cell_size == LARGE:
                        o_has_large = True
                    if cell_size > o_max_size:
                        o_max_size = cell_size

            if has_obs:
                continue

            # Mutual block: both players have an uncoverable Large piece on this line.
            # Neither player can ever complete this line.
            if p_has_large and o_has_large:
                continue

            # Case A: Uncontested lines
            if o_c == 0:
                if p_c == 3:
                    score += 3500.0
                    p_threats += 1
                elif p_c == 2:
                    score += 220.0
                elif p_c == 1:
                    score += 25.0
            elif p_c == 0:
                if o_c == 3:
                    score -= 3500.0
                    o_threats += 1
                elif o_c == 2:
                    score -= 220.0
                elif o_c == 1:
                    score -= 25.0
            # Case B: Mixed lines
            else:
                if not o_has_large:
                    if p_c == 3 and o_c == 1:
                        can_cover = p_has_L if o_max_size == MEDIUM else (p_has_L or p_has_M)
                        if can_cover:
                            score += 3000.0
                            p_threats += 1
                        else:
                            score += 250.0
                    elif p_c == 2 and p_has_L:
                        score += 140.0

                if not p_has_large:
                    if o_c == 3 and p_c == 1:
                        can_cover = o_has_L if p_max_size == MEDIUM else (o_has_L or o_has_M)
                        if can_cover:
                            score -= 3000.0
                            o_threats += 1
                        else:
                            score -= 250.0
                    elif o_c == 2 and o_has_L:
                        score -= 140.0

        # Multi-threat / Fork bonus
        if p_threats >= 2:
            score += 4500.0
        if o_threats >= 2:
            score -= 4500.0

        # -------------------------------------------------------------------------
        # 2. Reserve Pieces Advantage
        # -------------------------------------------------------------------------
        if reserves is not None:
            diff_L = int(reserves[player, LARGE]) - int(reserves[opponent, LARGE])
            diff_M = int(reserves[player, MEDIUM]) - int(reserves[opponent, MEDIUM])
            diff_S = int(reserves[player, SMALL]) - int(reserves[opponent, SMALL])
            score += 65.0 * diff_L + 30.0 * diff_M + 12.0 * diff_S

        # -------------------------------------------------------------------------
        # 3. Board Control, Piece Sizes & Active-Line Degrees
        # -------------------------------------------------------------------------
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                cell_owner = own[r][c]
                if cell_owner == EMPTY or cell_owner == OBSTACLE:
                    continue

                s = sz[r][c]
                size_bonus = 80.0 if s == LARGE else (40.0 if s == MEDIUM else 15.0)
                pos_bonus = 12.0 * STATIC_CELL_DEGREES[r][c]

                cell_val = size_bonus + pos_bonus
                if cell_owner == player:
                    score += cell_val
                else:
                    score -= cell_val

        # -------------------------------------------------------------------------
        # 4. Stack Analysis: Hidden Pieces & Pinned Pieces
        # -------------------------------------------------------------------------
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                stack = board[r, c]
                if stack[0] == OBSTACLE:
                    continue

                top_p = EMPTY
                under_p = EMPTY
                top_s = -1

                if stack[LARGE] != EMPTY:
                    top_p = int(stack[LARGE])
                    top_s = LARGE
                    under_p = int(stack[MEDIUM]) if stack[MEDIUM] != EMPTY else int(stack[SMALL])
                elif stack[MEDIUM] != EMPTY:
                    top_p = int(stack[MEDIUM])
                    top_s = MEDIUM
                    under_p = int(stack[SMALL])

                if under_p == EMPTY or top_s <= 0:
                    continue

                if top_p == player:
                    if under_p == player:
                        score += 45.0
                    elif under_p == opponent:
                        is_pinned = any(
                            sum(1 for rr, cc in ln if (rr != r or cc != c) and own[rr][cc] == opponent) >= 3
                            for ln in lines if (r, c) in ln
                        )
                        score -= 350.0 if is_pinned else 25.0
                elif top_p == opponent:
                    if under_p == player:
                        is_pinned = any(
                            sum(1 for rr, cc in ln if (rr != r or cc != c) and own[rr][cc] == player) >= 3
                            for ln in lines if (r, c) in ln
                        )
                        score += 350.0 if is_pinned else -30.0

        return score

    def _order_moves(self, board: np.ndarray, reserves: np.ndarray, moves: list[Move],
                     player: int, opponent: int, ply: int, pv_move: Move | None = None) -> list[Move]:
        """Order moves with TT move, tactical captures, killers, and history heuristic."""
        owners, sizes = top_view(board)
        own = owners.tolist()
        sz = sizes.tolist()
        killers = self.killer_moves[ply] if ply < len(self.killer_moves) else []

        def move_priority(m: Move) -> float:
            if pv_move is not None and m == pv_move:
                return 1000000.0  # Best move from previous search depth / TT entry

            r, c = m.dest
            dest_owner = own[r][c]
            dest_size = sz[r][c]
            prio = 0.0

            # 1. Covering opponent pieces (captures / neutralizations)
            if dest_owner == opponent:
                prio += 50000.0 + 100.0 * m.size + 10.0 * dest_size
            # 2. Killer moves (quiet moves that caused cutoffs at this ply)
            elif m in killers:
                prio += 25000.0
            # 3. History heuristic bonus
            else:
                key = (m.src, m.dest, m.size)
                prio += self.history_table.get(key, 0)

            # 4. Positional bonuses
            if dest_owner == player:
                prio += 20.0
            elif dest_owner == EMPTY:
                prio += 10.0

            if (r in (1, 2)) and (c in (1, 2)):
                prio += 25.0

            if m.size == LARGE:
                prio += 20.0
            elif m.size == MEDIUM:
                prio += 8.0

            if not m.is_placement():
                src_r, src_c = m.src
                stack = board[src_r, src_c]
                under = stack[MEDIUM] if m.size == LARGE and stack[MEDIUM] != EMPTY else stack[SMALL]
                if under == opponent:
                    prio -= 30.0

            return prio

        return sorted(moves, key=move_priority, reverse=True)

    def quiescence(self, board: np.ndarray, reserves: np.ndarray, alpha: float, beta: float,
                   player: int, opponent: int, last_mover: int, ply: int,
                   q_depth: int, deadline: float | None) -> float:
        """Quiescence search resolving immediate gobbling / tactical captures to eliminate horizon effect."""
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError()

        winner = check_winner(board, last_mover)
        if winner == player:
            return WIN_SCORE - ply
        if winner == opponent:
            return -WIN_SCORE + ply

        # Stand-pat evaluation
        stand_pat = self.evaluate(board, player, opponent, reserves)
        if q_depth <= 0:
            return stand_pat

        current_player = player if (last_mover == opponent) else opponent
        is_maximizing = (current_player == player)

        if is_maximizing:
            if stand_pat >= beta:
                return beta
            alpha = max(alpha, stand_pat)
        else:
            if stand_pat <= alpha:
                return alpha
            beta = min(beta, stand_pat)

        moves = get_valid_moves(board, reserves, current_player)
        if not moves:
            return stand_pat

        # Filter strictly tactical moves: moves covering an opponent piece
        owners, _ = top_view(board)
        other_player = opponent if is_maximizing else player
        tactical_moves = [m for m in moves if owners[m.dest[0], m.dest[1]] == other_player]

        if not tactical_moves:
            return stand_pat

        ordered = self._order_moves(board, reserves, tactical_moves, current_player, other_player, ply)

        if is_maximizing:
            for m in ordered:
                nb, nr = copy_state(board, reserves)
                execute_move(nb, nr, current_player, m)
                val = self.quiescence(nb, nr, alpha, beta, player, opponent, current_player, ply + 1, q_depth - 1, deadline)
                if val > alpha:
                    alpha = val
                if beta <= alpha:
                    break
            return alpha
        else:
            for m in ordered:
                nb, nr = copy_state(board, reserves)
                execute_move(nb, nr, current_player, m)
                val = self.quiescence(nb, nr, alpha, beta, player, opponent, current_player, ply + 1, q_depth - 1, deadline)
                if val < beta:
                    beta = val
                if beta <= alpha:
                    break
            return beta

    def minimax(self, board: np.ndarray, reserves: np.ndarray, depth: int,
                maximizing_player: bool, alpha: float, beta: float,
                player: int, opponent: int, last_mover: int, ply: int,
                deadline: float | None = None) -> float:
        """Alpha-Beta Minimax search with Transposition Table, Quiescence, and Killer Heuristic."""
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError()

        winner = check_winner(board, last_mover)
        if winner == player:
            return WIN_SCORE - ply
        if winner == opponent:
            return -WIN_SCORE + ply

        if ply >= MAX_PLIES:
            return 0.0

        current_player = player if maximizing_player else opponent

        # Transposition Table probe
        tt_key = state_key(board, reserves, current_player)
        tt_entry = self.tt.get(tt_key)
        tt_move = None
        if tt_entry is not None:
            tt_depth, tt_score, tt_flag, tt_move = tt_entry
            if tt_depth >= depth:
                if tt_flag == FLAG_EXACT:
                    return tt_score
                elif tt_flag == FLAG_LOWERBOUND:
                    alpha = max(alpha, tt_score)
                elif tt_flag == FLAG_UPPERBOUND:
                    beta = min(beta, tt_score)
                if beta <= alpha:
                    return tt_score

        # Leaf node: proceed to Quiescence Search
        if depth <= 0:
            return self.quiescence(board, reserves, alpha, beta, player, opponent, last_mover, ply, 2, deadline)

        moves = get_valid_moves(board, reserves, current_player)
        if not moves:
            return -WIN_SCORE + ply if maximizing_player else WIN_SCORE - ply

        ordered_moves = self._order_moves(board, reserves, moves, current_player, 3 - current_player, ply, pv_move=tt_move)

        best_move = ordered_moves[0]
        initial_alpha = alpha

        if maximizing_player:
            best = -inf
            for move in ordered_moves:
                next_board, next_reserves = copy_state(board, reserves)
                execute_move(next_board, next_reserves, current_player, move)

                val = self.minimax(
                    next_board, next_reserves, depth - 1, False,
                    alpha, beta, player, opponent, current_player, ply + 1, deadline
                )
                if val > best:
                    best = val
                    best_move = move
                alpha = max(alpha, best)
                if beta <= alpha:
                    # Beta cutoff: record killer move and history
                    if move.src is not None or board[move.dest[0], move.dest[1], 0] == EMPTY:
                        killers = self.killer_moves[ply]
                        if move not in killers:
                            killers.insert(0, move)
                            if len(killers) > 2:
                                killers.pop()
                    key = (move.src, move.dest, move.size)
                    self.history_table[key] = self.history_table.get(key, 0) + depth * depth
                    break
        else:
            best = inf
            for move in ordered_moves:
                next_board, next_reserves = copy_state(board, reserves)
                execute_move(next_board, next_reserves, current_player, move)

                val = self.minimax(
                    next_board, next_reserves, depth - 1, True,
                    alpha, beta, player, opponent, current_player, ply + 1, deadline
                )
                if val < best:
                    best = val
                    best_move = move
                beta = min(beta, best)
                if beta <= alpha:
                    if move.src is not None or board[move.dest[0], move.dest[1], 0] == EMPTY:
                        killers = self.killer_moves[ply]
                        if move not in killers:
                            killers.insert(0, move)
                            if len(killers) > 2:
                                killers.pop()
                    key = (move.src, move.dest, move.size)
                    self.history_table[key] = self.history_table.get(key, 0) + depth * depth
                    break

        # Transposition Table record
        if best <= initial_alpha:
            flag = FLAG_UPPERBOUND
        elif best >= beta:
            flag = FLAG_LOWERBOUND
        else:
            flag = FLAG_EXACT
        self.tt[tt_key] = (depth, best, flag, best_move)

        return best

    def step(self, board: np.ndarray, reserves: np.ndarray, player: int, opponent: int) -> Move:
        """Choose the best legal move using Iterative Deepening Minimax with TT and Quiescence."""
        start_time = time.perf_counter()
        deadline = start_time + self.time_budget
        current_ply = 2 * self.turn_count + (player - 1)
        self.turn_count += 1

        # Clear killer moves for new turn
        self.killer_moves = [[] for _ in range(MAX_PLIES + 10)]

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return Move(None, (0, 0), SMALL)

        # ---------------------------------------------------------------------
        # 1. Fast Tactical Pre-Filter: Immediate Wins & Anti-Suicide
        # ---------------------------------------------------------------------
        safe_moves = []
        for m in moves:
            b_next, r_next = copy_state(board, reserves)
            execute_move(b_next, r_next, player, m)
            w = check_winner(b_next, player)
            if w == player:
                return m  # Immediate win found! Play instantly.
            if w == opponent:
                continue  # Suicide: uncovers opponent's 4-in-a-row. Discard!
            safe_moves.append(m)

        search_moves = safe_moves if safe_moves else moves
        if len(search_moves) == 1:
            return search_moves[0]

        # ---------------------------------------------------------------------
        # 2. Iterative Deepening Search with TT
        # ---------------------------------------------------------------------
        best_move = search_moves[0]
        max_depth = 5 if len(search_moves) <= 25 else 4

        for target_depth in range(2, max_depth + 1):
            if time.perf_counter() >= deadline - 0.2:
                break

            current_best_move = best_move
            current_best_score = -inf
            alpha = -inf
            beta = inf
            completed_depth = True

            iter_ordered = self._order_moves(board, reserves, search_moves, player, opponent, current_ply, pv_move=best_move)

            for m in iter_ordered:
                if time.perf_counter() >= deadline:
                    completed_depth = False
                    break

                b_next, r_next = copy_state(board, reserves)
                execute_move(b_next, r_next, player, m)

                try:
                    score = self.minimax(
                        b_next, r_next, target_depth - 1, False,
                        alpha, beta, player, opponent, player,
                        current_ply + 1, deadline
                    )
                except TimeoutError:
                    completed_depth = False
                    break

                if score > current_best_score:
                    current_best_score = score
                    current_best_move = m

                alpha = max(alpha, current_best_score)

            if completed_depth:
                best_move = current_best_move
                if current_best_score >= WIN_SCORE - 50:
                    break

        return best_move
