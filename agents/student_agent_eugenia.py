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

WIN_SCORE = 100000 # Ensure agent prioritizes win over any heuristic score

@register_agent("student_agent_eugenia") # do not change this string
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()
        self.depth = 2       # Agent searches two moves ahead (explore 2 levels of game tree)
        self.turn_count = 0  # Keep track nb turns our agent has played

    '''
    Evaluation function
    Only our pieces on a line: Add 10^n points (n = nb squares we control on that line)
    Only opponent pieces on a line: Subtract 10^n points (n = nb squares opponent controls)
    Both players have pieces on a line: Ignore that line (score 0)
    --> We need to optimize this to consider covering opponent's piece
    Line contains an obstacle: Ignore that line (score 0)
    '''
    def evaluate(self, board, player, opponent):
        # Only consider pieces visible on top of each stack
        # TODO: Improve
        owners, sizes = top_view(board) # Get visible pieces
        score = 0

        # Go through every line on the board (horiz, vert, diag)
        # and collect owner + size of visible piece in each square of line
        for line in LINES[constants.WIN_LENGTH]:

            cells = []
            sizes = []
            for r, c in line:
                cells.append(owners[r, c])
                sizes.append(sizes[r, c])

            # Don't evaluate line containing an obstacle
            # since we can't win anyways
            if constants.OBSTACLE in cells:
                continue

            mine = cells.count(player)
            theirs = cells.count(opponent)

            # Skip lines that containing both players
            # (Heuristic currently only rewards lines controlled by 1 player)
            if mine > 0 and theirs > 0:
                continue

            # Give higher scores to lines where we have more pieces
            # Use exponential to reward lines that are closer to
            # winning much more heavily
            if mine > 0:
                score += 10 ** mine # TODO: Replace arbitrary value

            # Subtract points for lines where the opponent has pieces
            # to discourage agent from choosing positions where
            # opponent close to winning
            if theirs > 0:
                score -= 10 ** theirs

        return score

    # reserves: remaining unused pieces
    # depth: how many more moves to search
    # maximizing_player: boolean that indicates if it's our agent's turn
    # alpha: best score max can guarantee so far
    # beta: best score min player can guarantee so far
    # player: our player id
    def minimax(self, board, reserves, depth,
                maximizing_player, alpha, beta,
                player, opponent, last_mover, ply):

        # Check if the game has ended
        winner = check_winner(board, last_mover)

        if winner == player:
            return WIN_SCORE

        if winner == opponent:
            return -WIN_SCORE

        # If nobody won yet, game is a draw after 100 plies
        if ply >= constants.MAX_PLIES:
            return 0

        current_player = player if maximizing_player else opponent
        moves = get_valid_moves(board, reserves, current_player)

        # Terminal state, stop searching and return heuristic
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

                # Score we get after recursively going down
                # Minimax tree and evaluating leaf nodes
                val = self.minimax(
                    next_board, next_reserves,
                    depth - 1, False,
                    alpha, beta, player, opponent,
                    current_player,
                    ply + 1
                )

                best = max(best, val)
                alpha = max(alpha, best)

                # Prune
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

                # Prune
                if beta <= alpha:
                    break

            return best

    # Choose which move our agent should play
    # (Returns best legal move found by alpha-beta)
    def step(self, board, reserves, player, opponent):
        # Keep track current ply
        # * 2 bc two players alternate turn
        # If we're player 1, player - 1 = 0.
        # If we're player 2, player - 1 = 1
        # bc player 1 alr made one extra move before us
        current_ply = 2 * self.turn_count + (player - 1)
        self.turn_count += 1

        moves = get_valid_moves(board, reserves, player)

        # Initialize best move and score
        best_move = moves[0]
        best_score = -inf

        alpha = -inf
        beta = inf

        # Keep track of which move gives us the highest minimax score
        for move in moves:
            # Copy board and reserves
            next_board, next_reserves = copy_state(board, reserves)
            # Simulate our move
            execute_move(next_board, next_reserves, player, move)

            # Call minimax to explore opponent's possible responses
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
