"""Student agent: edit ONLY this file."""
from math import inf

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

WIN_SCORE = 100000


@register_agent("student_agent") # do not change this string
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()
        self.name = "AlphaBetaAgent"
        self.depth = 2
        self.turn_count = 0  # Keep track nb turns our agent has played

    def evaluate(self, board, player, opponent):
        """
        Evaluate a non-terminal board from our perspective.
        Positive = good for us.
        Negative = good for opponent.
        """
        # Only consider pieces visible on top of each stack
        owners, _ = top_view(board)
        score = 0

        # Check each possible winning line on the board
        for line in LINES[constants.WIN_LENGTH]:
            cells = [owners[r, c] for r, c in line]

            # Line containing an obstacle cannot be won
            if constants.OBSTACLE in cells:
                continue

            mine = cells.count(player)
            theirs = cells.count(opponent)

            # Line containing both players is not immediately completable without covering or moving pieces
            if mine > 0 and theirs > 0:
                continue

            # Give higher scores to lines where we have more pieces
            if mine > 0:
                score += 10 ** mine

            # Subtract points for lines where the opponent has pieces
            if theirs > 0:
                score -= 10 ** theirs

        return score

    def minimax(self, board, reserves, depth,
                maximizing_player, alpha, beta,
                player, opponent, last_mover, ply):

        # Check if the game has ended
        # A win/loss is more important than any heuristic score
        if last_mover is not None:
            winner = check_winner(board, last_mover)

            if winner == player:
                return WIN_SCORE

            if winner == opponent:
                return -WIN_SCORE

        # The game is a draw after 100 plies unless someone just won
        if ply >= constants.MAX_PLIES:
            return 0

        current_player = player if maximizing_player else opponent

        # Unlike the binary tree example, we can have more than 2 moves
        moves = get_valid_moves(board, reserves, current_player)

        if not moves:
            return -WIN_SCORE if maximizing_player else WIN_SCORE

        if depth == 0:
            return self.evaluate(board, player, opponent)

        if maximizing_player:
            best = -float("inf")

            for move in moves:
                # Simulate the move on a copy so the original board
                # and reserves aren't modified
                next_board, next_reserves = copy_state(board, reserves)
                execute_move(next_board, next_reserves,
                             current_player, move)

                val = self.minimax(
                    next_board, next_reserves,
                    depth - 1, False,
                    alpha, beta, player, opponent,
                    current_player,
                    ply + 1
                )

                best = max(best, val)
                alpha = max(alpha, best)

                if beta <= alpha:
                    break

            return best

        else:
            best = float("inf")

            for move in moves:
                next_board, next_reserves = copy_state(board, reserves)
                execute_move(next_board, next_reserves,
                             current_player, move)

                val = self.minimax(
                    next_board, next_reserves,
                    depth - 1, True,
                    alpha, beta, player, opponent,
                    current_player,
                    ply + 1
                )

                best = min(best, val)
                beta = min(beta, best)

                if beta <= alpha:
                    break

            return best

    def step(self, board, reserves, player, opponent):
        """
        Called by the game engine.

        Returns the best legal move found by alpha-beta.
        """
        # The engine doesn't pass the current ply, so calculate it
        # using our turn count and whether we are P1 or P2.
        # This assumes players alternate without skipped turns.
        current_ply = 2 * self.turn_count + (player - 1)
        self.turn_count += 1

        moves = get_valid_moves(board, reserves, player)

        if not moves:
            return None

        # Keep track of which move gives us the highest minimax score
        best_move = moves[0]
        best_score = -inf

        alpha = -inf
        beta = inf

        for move in moves:
            next_board, next_reserves = copy_state(
                board, reserves
            )
            execute_move(
                next_board, next_reserves,
                player, move
            )

            # Our move has already been simulated, so search the
            # opponent's response with one less level of depth
            score = self.minimax(
                next_board,
                next_reserves,
                self.depth - 1,
                False,
                alpha,
                beta,
                player,
                opponent,
                player,
                current_ply + 1
            )

            if score > best_score:
                best_score = score
                best_move = move

            alpha = max(alpha, best_score)

        return best_move
