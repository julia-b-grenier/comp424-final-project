"""Student agent: improved Minimax agent with advanced evaluation function."""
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

STATIC_CELL_DEGREES = (
    (3, 2, 2, 3),
    (2, 3, 3, 2),
    (2, 3, 3, 2),
    (3, 2, 2, 3),
)


@register_agent("student_agent_julia")
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()
        self.depth = 3
        self.turn_count = 0
        self.time_budget = 1.6  # Safety margin below 2.0s STEP_TIME_LIMIT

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
                    # Open 3-in-a-row threat (empty 4th cell)
                    score += 3500.0
                    p_threats += 1
                elif p_c == 2:
                    score += 220.0
                elif p_c == 1:
                    score += 25.0
            elif p_c == 0:
                if o_c == 3:
                    # Opponent open 3-in-a-row threat
                    score -= 3500.0
                    o_threats += 1
                elif o_c == 2:
                    score -= 220.0
                elif o_c == 1:
                    score -= 25.0
            # Case B: Mixed lines
            else:
                # Can player win on this line?
                # Only possible if opponent does NOT hold a permanent Large piece
                if not o_has_large:
                    if p_c == 3 and o_c == 1:
                        # Gobble-threat: 1 opponent piece to cover
                        can_cover = p_has_L if o_max_size == MEDIUM else (p_has_L or p_has_M)
                        if can_cover:
                            score += 3000.0
                            p_threats += 1
                        else:
                            score += 250.0
                    elif p_c == 2 and p_has_L:
                        score += 140.0

                # Can opponent win on this line?
                # Only possible if player does NOT hold a permanent Large piece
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
                # Size permanence bonus: Large pieces are permanent locks
                size_bonus = 80.0 if s == LARGE else (40.0 if s == MEDIUM else 15.0)
                # Positional degree: lines passing through this cell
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

                # Determine top piece and the piece immediately beneath it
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
                        # Nested friendly piece: moving top piece retains square ownership
                        score += 45.0
                    elif under_p == opponent:
                        # Covering opponent: if lifting our piece gives opponent a win,
                        # this piece is strictly pinned (cannot move)!
                        # Check if opponent has 3 visible pieces in any line through (r, c)
                        is_pinned = False
                        for ln in lines:
                            if (r, c) in ln:
                                # Count opponent top pieces on this line excluding this cell
                                opp_line_count = sum(1 for rr, cc in ln if (rr != r or cc != c) and own[rr][cc] == opponent)
                                if opp_line_count >= 3:
                                    is_pinned = True
                                    break
                        if is_pinned:
                            score -= 350.0  # Pinned piece is a severe tactical liability
                        else:
                            score -= 25.0
                elif top_p == opponent:
                    if under_p == player:
                        # Opponent covers our piece: opponent is restricted from moving
                        is_pinned = False
                        for ln in lines:
                            if (r, c) in ln:
                                my_line_count = sum(1 for rr, cc in ln if (rr != r or cc != c) and own[rr][cc] == player)
                                if my_line_count >= 3:
                                    is_pinned = True
                                    break
                        if is_pinned:
                            score += 350.0  # Opponent piece is pinned; great for us
                        else:
                            score += 30.0

        return score

    def _order_moves(self, board: np.ndarray, reserves: np.ndarray, moves: list[Move],
                     player: int, opponent: int, pv_move: Move | None = None) -> list[Move]:
        """Order moves to maximize Alpha-Beta pruning cutoffs."""
        owners, sizes = top_view(board)
        own = owners.tolist()
        sz = sizes.tolist()

        def move_priority(m: Move) -> float:
            if pv_move is not None and m == pv_move:
                return 100000.0  # Best move from previous search depth tried first

            r, c = m.dest
            dest_owner = own[r][c]
            dest_size = sz[r][c]
            prio = 0.0

            # 1. Covering opponent pieces (captures / neutralizations)
            if dest_owner == opponent:
                prio += 60.0 + 15.0 * m.size + 10.0 * dest_size
            # 2. Covering own piece (nesting)
            elif dest_owner == player:
                prio += 20.0
            # 3. Empty cell
            else:
                prio += 10.0

            # 4. Center / intersection squares
            if (r in (1, 2)) and (c in (1, 2)):
                prio += 25.0

            # 5. Piece size preference
            if m.size == LARGE:
                prio += 20.0
            elif m.size == MEDIUM:
                prio += 8.0

            # 6. Placement vs board move
            if m.is_placement():
                prio += 5.0
            else:
                # Lifting a piece: check if uncovering opponent piece is risky
                src_r, src_c = m.src
                stack = board[src_r, src_c]
                under = stack[MEDIUM] if m.size == LARGE and stack[MEDIUM] != EMPTY else stack[SMALL]
                if under == opponent:
                    prio -= 30.0  # Caution: lifts off opponent piece

            return prio

        return sorted(moves, key=move_priority, reverse=True)

    def minimax(self, board: np.ndarray, reserves: np.ndarray, depth: int,
                maximizing_player: bool, alpha: float, beta: float,
                player: int, opponent: int, last_mover: int, ply: int,
                deadline: float | None = None) -> float:
        """Alpha-Beta Minimax search with terminal depth-adjusted scoring."""
        # Time cutoff check
        if deadline is not None and time.perf_counter() >= deadline:
            raise TimeoutError()

        # Terminal state check
        winner = check_winner(board, last_mover)
        if winner == player:
            return WIN_SCORE - ply
        if winner == opponent:
            return -WIN_SCORE + ply

        if ply >= MAX_PLIES:
            return 0.0

        current_player = player if maximizing_player else opponent

        # Leaf node evaluation
        if depth <= 0:
            return self.evaluate(board, player, opponent, reserves)

        moves = get_valid_moves(board, reserves, current_player)
        if not moves:
            # Current player has no legal moves and loses
            return -WIN_SCORE + ply if maximizing_player else WIN_SCORE - ply

        ordered_moves = self._order_moves(board, reserves, moves, current_player, 3 - current_player)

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
                alpha = max(alpha, best)
                if beta <= alpha:
                    break  # Beta cut-off
            return best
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
                beta = min(beta, best)
                if beta <= alpha:
                    break  # Alpha cut-off
            return best

    def step(self, board: np.ndarray, reserves: np.ndarray, player: int, opponent: int) -> Move:
        """
        Choose the best legal move using Iterative Deepening Alpha-Beta search.
        
        Guarantees safety under the 2.0s time limit and ensures tactical accuracy:
        1. Checks for immediate wins (depth 1 win played instantly).
        2. Filters out suicidal moves that uncover opponent 4-in-a-row.
        3. Uses iterative deepening (depths 2, 3, and 4 if time permits).
        """
        start_time = time.perf_counter()
        deadline = start_time + self.time_budget
        current_ply = 2 * self.turn_count + (player - 1)
        self.turn_count += 1

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            return Move(None, (0, 0), SMALL)  # Fallback if stuck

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

        # If all moves are suicidal, we have no choice but to pick any legal move
        search_moves = safe_moves if safe_moves else moves
        if len(search_moves) == 1:
            return search_moves[0]

        # ---------------------------------------------------------------------
        # 2. Iterative Deepening Search (depths 2, 3, 4)
        # ---------------------------------------------------------------------
        best_move = search_moves[0]
        ordered_moves = self._order_moves(board, reserves, search_moves, player, opponent)

        max_depth = 4 if len(search_moves) <= 30 else 3

        for target_depth in range(2, max_depth + 1):
            if time.perf_counter() >= deadline - 0.2:
                break

            current_best_move = best_move
            current_best_score = -inf
            alpha = -inf
            beta = inf
            completed_depth = True

            # Order moves with the best move from the previous iteration first
            iter_ordered = self._order_moves(board, reserves, search_moves, player, opponent, pv_move=best_move)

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
                # If we found a guaranteed winning line, stop searching
                if best_score := current_best_score >= WIN_SCORE - 50:
                    break

        return best_move
