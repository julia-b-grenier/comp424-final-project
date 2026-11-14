"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

from copy import deepcopy
import random
import math

class Node:
    def __init__(self, board, depth, reserves, parent=None, player=None):
        self.wins = 0

        self.visits = 1

        self.children = []

        self.board = board
        self.parent = parent
        self.reserves = reserves        
        self.player = player

        self.depth = depth
        self.untried_moves = get_valid_moves(board, reserves, player)

    def opposite_player(self):
        if self.player == 1:
            return 0
        else:
            return 1

    # Check if node is terminal
    def is_terminal(self):
        return (
            check_winner(self.board, self.player) != 0 or
            len(get_valid_moves(self.board, self.reserves, self.player)) == 0 or
            self.depth == 50
        )

    # Check if all actions are explored
    def is_fully_expanded(self):
        return len(self.reserves) == 0 # TODO: verify this is needed/accurate

    # Expand node
    def expand(self):
        move = self.untried_moves.pop()

        new_board, new_reserve = after(self.board, self.reserves, self.player, self.opposite_player(), move)

        child = Node(new_board, self.depth+1, parent=self, reserves=new_reserve, player=self.opposite_player())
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
        board = deepcopy(self.board)
        reserves = deepcopy(self.reserves)
        player = self.player

        while True:
            winner = check_winner(board, player)
            if winner is not None:
                return winner
            moves = get_valid_moves(board, reserves, player)
            if not moves:
                return None
            move = random.choice(moves)
            board, reserves = after(board, reserves, player, move)
            player = 1 if player == 2 else 2

    def backpropagate(self, winner):
        self.visits += 1

        if self.player is not None:
            if winner is None:
                self.wins += 0.5
            elif winner == self.player:
                self.wins += 1.0

        if self.parent:
            self.parent.backpropagate(winner)

def mcts_search(initial_board, initial_reserves, player, iterations=10):
    root = Node(initial_board, 0, initial_reserves, parent=None, player=player)

    for _ in range(iterations):
        node = root

        while not node.is_terminal(): # TODO: verify ok removed and node.is_fully_expanded():
            node = node.best_child()

        if not node.is_terminal():
            node = node.expand()

        winner = node.rollout()
        node.backpropagate(winner)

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

@register_agent("student_agent")          # do not change this string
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
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        
        # moves = get_valid_moves(board, reserves, player)

        # safe = []# moves after which the opponent cannot win at once
        # for mv in moves:
        #     b, r = after(board, reserves, player, mv)
        #     w = check_winner(b, player)
        #     if w == player:
        #         return mv # this move wins the game now
        #     if w == opponent:
        #         continue # lifting this piece uncovers the opponent's line
        #     # Keep the move only if no reply of the opponent wins at once.
        #     opponent_wins = any(check_winner(after(b, r, opponent, om)[0], opponent) == opponent
        #                         for om in get_valid_moves(b, r, opponent))
        #     if not opponent_wins:
        #         safe.append(mv)
        # pool = safe or moves                        # every move loses at once: play any of them

        # # root node
        # root = pool[int(self.rng.integers(len(pool)))]

        return mcts_search(board, reserves, player, iterations=500)
