"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time
import random
import math


class Node:
    def __init__(self, board, depth, reserves, parent=None, player=None, action=None, untried_moves=None):
        self.wins = 0.0
        self.visits = 0
        self.children = []

        self.board = board
        self.parent = parent
        self.reserves = reserves
        self.player = player
        self.action = action
        self.depth = depth

        # Check winner right after parent's move (self.opposite_player() is last_mover)
        self.winner = check_winner(self.board, self.opposite_player()) if parent is not None else 0

        if self.winner != 0 or self.depth >= 20:
            self.untried_moves = []
        elif untried_moves is not None:
            self.untried_moves = list(untried_moves)
            random.shuffle(self.untried_moves)
        else:
            self.untried_moves = get_valid_moves(board, reserves, player)
            random.shuffle(self.untried_moves)

    def opposite_player(self):
        if self.player == 1:
            return 2
        else:
            return 1

    # Check if node is terminal
    def is_terminal(self):
        # self.opposite_player() is the last_mover who created self.board
        return (
            self.winner != 0 or
            len(self.untried_moves) == 0 or
            self.depth >= 50
        )

    # Check if all actions are explored
    def is_fully_expanded(self):
        return len(self.untried_moves) == 0

    # Expand node
    def expand(self):
        move = self.untried_moves.pop()

        new_board, new_reserve = after(self.board, self.reserves, self.player, move)

        child = Node(
            new_board,
            self.depth + 1,
            reserves=new_reserve,
            parent=self,
            player=self.opposite_player(),
            action=move
        )
        self.children.append(child)
        return child

    # Select best child using UCB
    def best_child(self, c=1.4):
        for child in self.children:
            if child.visits == 0:
                return child

        def ucb(child):
            exploit = child.wins / child.visits
            explore = c * math.sqrt(math.log(self.visits) / child.visits)
            return exploit + explore

        return max(self.children, key=ucb)

    def rollout(self):
        # Check if the node is already won by the move that led here
        if self.winner in (1, 2):
            return self.winner

        board, reserves = copy_state(self.board, self.reserves)
        player = self.player

        for _ in range(12):  # prevent infinite loops in cyclic games, limit depth to 12
            move = random_move(board, reserves, player) # picking a random valid move
            if move is None:
                return 0
            
            execute_move(board, reserves, player, move)

            # `player` just moved, so `player` is `last_mover`
            winner = check_winner(board, player)
            if winner in (1, 2):
                return winner

            player = 2 if player == 1 else 1

        return 0

    def backpropagate(self, winner):
        node = self
        while node is not None:
            node.visits += 1
            if winner in (1, 2):
                if winner != node.player:
                    node.wins += 1.0
            else:
                node.wins += 0.5
            node = node.parent

def get_tactical_moves(board, reserves, player, opponent, start_time, time_limit):
    """Return (instant_winning_move, safe_moves_pool)."""
    moves = get_valid_moves(board, reserves, player)
    if not moves:
        return None, []

    non_suicidal = []
    for mv in moves:
        b, r = after(board, reserves, player, mv)
        w = check_winner(b, player)
        if w == player:
            return mv, [mv]  # Instant win! Play immediately.
        if w == opponent:
            continue  # Uncovered opponent's line; never play this.
        non_suicidal.append((mv, b, r))

    if not non_suicidal:
        return moves[0], moves

    # Filter out moves where opponent can win immediately on the next turn
    safe = []
    for mv, b, r in non_suicidal:
        if time.perf_counter() - start_time > time_limit * 0.4:
            # Don't spend more than 40% of time budget on lookahead filtering
            safe.append(mv)
            continue

        opp_moves = get_valid_moves(b, r, opponent)
        opponent_wins = False
        for om in opp_moves:
            ob, _ = after(b, r, opponent, om)
            if check_winner(ob, opponent) == opponent:
                opponent_wins = True
                break
        if not opponent_wins:
            safe.append(mv)

    pool = safe if safe else [mv for mv, _, _ in non_suicidal]
    return None, pool

def mcts_search(initial_board, initial_reserves, player, opponent, start_time, time_limit, iterations=500):
    win_move, candidate_moves = get_tactical_moves(
        initial_board, initial_reserves, player, opponent, start_time, time_limit
    )
    if win_move is not None:
        return win_move
    if len(candidate_moves) == 1:
        return candidate_moves[0]
    
    root = Node(
        initial_board,
        0,
        initial_reserves,
        parent=None,
        player=player,
        untried_moves=candidate_moves
    )

    if not root.untried_moves:
        return None

    for _ in range(iterations):
        # Stop safely before hitting STEP_TIME_LIMIT
        if time.perf_counter() - start_time > time_limit:
            break

        node = root

        # Selection
        while not node.is_terminal() and node.is_fully_expanded():
            node = node.best_child()

        # Expansion
        if not node.is_terminal():
            node = node.expand()

        # Simulation
        winner = node.rollout()

        # Backpropagation
        node.backpropagate(winner)

    if not root.children:
        return random.choice(root.untried_moves)

    best = max(root.children, key=lambda c: c.visits)
    return best.action

def after(board, reserves, player, move):
    """Return the position after `player` plays `move`. The original arrays are not changed.

    Takes:   board, reserves - the position before the move.
             player          - the player who moves, 1 or 2.
             move            - a legal Move for that player.
    Returns: (board, reserves), new arrays with the move played.
    Example: b2, r2 = after(board, reserves, 1, Move(None, (0, 0), LARGE))
    """
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r

@register_agent("student_agent_mcts")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # Leave a 0.1s safety margin below STEP_TIME_LIMIT
        budget = max(0.05, STEP_TIME_LIMIT - 0.1)
        return mcts_search(board, reserves, player, opponent, start, budget, iterations=1000)
