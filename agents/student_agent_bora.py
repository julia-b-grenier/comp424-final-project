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

@register_agent("student_agent_bora") # do not change this string
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()
        self.depth = 2       # Agent searches two moves ahead (explore 2 levels of game tree)
        self.turn_count = 0  # Keep track nb turns our agent has played

    def evaluate(self, board, reserves, player, opponent):
        """Score lines, threats, and reserves from player's perspective."""
        top_owners, top_sizes = top_view(board)
        owners = top_owners.tolist()
        sizes = top_sizes.tolist()
        stock = reserves.tolist()
        length = constants.WIN_LENGTH
        line_weights = (0, 4, 36, 0) if length == 3 else (0, 4, 16, 56, 0) # weights for lines of length 0, 1, 2, 3, 4

        scores = {}
        for side, other in ((player, opponent), (opponent, player)):
            reserve = stock[side]
            score = reserve[0] + 2 * reserve[1] + 4 * reserve[2]
            largest_reserve = next(
                (size for size in (2, 1, 0) if reserve[size]), -1
            )
            movable = []
            if constants.ALLOW_MOVES:
                movable = [
                    (r, c, sizes[r][c])
                    for r, row in enumerate(owners)
                    for c, owner in enumerate(row)
                    if owner == side
                ]

            # threat_cells: cells that can be filled to create a winning line
            threat_cells = set()
            for line in LINES[length]:
                if any(owners[r][c] == constants.OBSTACLE for r, c in line):
                    continue

                controlled = [(r, c) for r, c in line if owners[r][c] == side]
                if not controlled:
                    continue

                gaps = [(r, c) for r, c in line if owners[r][c] != side]
                blockers = [(r, c) for r, c in gaps if owners[r][c] == other]
                if all(sizes[r][c] < constants.LARGE for r, c in blockers):
                    line_score = line_weights[len(controlled)]
                    line_score += 3 * sum(
                        sizes[r][c] == constants.LARGE for r, c in controlled
                    )
                    score += line_score / (3 ** len(blockers))

                if len(gaps) == 1:
                    r, c = gaps[0]
                    gap_size = sizes[r][c]
                    if largest_reserve > gap_size or any(
                        size > gap_size and (sr, sc) not in line
                        for sr, sc, size in movable
                    ):
                        threat_cells.add((r, c))

                    # lifting the blocker would expose a winning line
                    if blockers and constants.ALLOW_MOVES:
                        for size in range(gap_size - 1, -1, -1):
                            hidden = board[r, c, size]
                            if hidden != constants.EMPTY:
                                if hidden == side:
                                    score += 20
                                break
            
            # add points for each threat cell, and bonus if multiple threats
            score += 32 * len(threat_cells)
            if len(threat_cells) >= 2:
                score += 80
            scores[side] = score

        # positive score if we have more points than opponent, negative if opponent has more
        return scores[player] - scores[opponent]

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

        if depth == 0:
            return self.evaluate(board, reserves, player, opponent)

        current_player = player if maximizing_player else opponent
        moves = get_valid_moves(board, reserves, current_player)
        if not moves:
            if constants.ALLOW_MOVES:
                return -WIN_SCORE if maximizing_player else WIN_SCORE
            if not get_valid_moves(board, reserves, 3 - current_player):
                return 0
            return self.minimax(
                board, reserves, depth - 1, not maximizing_player,
                alpha, beta, player, opponent, last_mover, ply + 1,
            )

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
        if not moves:
            return None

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
