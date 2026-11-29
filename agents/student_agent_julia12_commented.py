"""
===============================================================================
HIGH-LEVEL ARCHITECTURE & OVERVIEW
===============================================================================

1. General Decision-Making Strategy
-----------------------------------
The agent acts as a rational adversarial searcher: it assumes both it and its
opponent always choose the best available move. Because the game tree is far too
large to solve exhaustively from the opening within the 2.0-second per-move
limit (``STEP_TIME_LIMIT``), the agent combines:
- **Iterative Deepening** under a 1.78-second time budget (leaving a ~220 ms
  safety margin below the 2.0-second hard limit so it never incurs a timeout
  strike).
- **Negamax Alpha-Beta Search** with **Principal Variation Search (PVS)** to
  prune branches that cannot affect the final decision.
- **Heuristic Static Evaluation** at leaf nodes to estimate who is winning
  when neither player has achieved a terminal line within the search horizon.

2. Search Architecture
----------------------
The search engine consists of three cooperating layers:
- **Iterative Deepening Driver (``step``):** Runs full-width searches at
  increasing depths (1, 2, 3, ...), retaining the best move only from fully
  completed iterations. If a time-limit exception (``SearchTimeout``) interrupts
  a deeper iteration, the agent safely falls back to the previous completed
  iteration's move.

- **Main Tree Search (``search``):** Implements **Negamax PVS** enhanced with:
  - *Transposition Table (TT)* caching previously analyzed positions across
    depths and turns. In game-playing, "transposition" means reaching the exact 
    same game state via two or more different sequences of moves. Both sequence
    produce the exact same board, reserves and player-to-move. Without caching, 
    a standard tree search treats these as two separate branches and re-explores 
    the entire subtree below that position twice. A Transposition Table (TT) 
    collapses those duplicate branches in the search tree into a single shared node.
  - *O(1) Immediate Win Shortcut* (``winning_move``) to detect mate-in-1 before
    generating moves. The term "mate" means a forced win.
  - *Staged Move Generation* that tests the cached TT best move first before
    paying the cost of generating and sorting the remaining moves. Here, "tests"
    means that we recursively search that move first to see if it already causes
    a beta cutoff. If there is a beta cutoff(TT best move scores >= beta), then
    it returns immediately and avoid generating, scoring and sorting the other
    20~40 legal moves at that node.
  - *Horizon Threat Extension* (+1 ply at depth 1 when defending an immediate
    opponent win) to keep tactical defenses from falling just past the horizon.
  - *Safe Late Move Reductions (LMR)* to search unpromising late quiet moves at
    reduced depth, with an automatic full-depth re-search if a reduced move
    unexpectedly beats ``alpha``.
  - *Killer Move* and *History* heuristics to dynamically improve move ordering
    from beta cutoffs encountered during search.

- **Quiescence Search (``quiescence``):** At depth 0 (the main search horizon),
  instead of calling the static evaluator immediately on a volatile position,
  quiescence search explores up to 2 extra plies of opponent-gobbling captures
  ("tactical exchanges") so temporary gobbles are resolved before scoring.

3. Evaluation Approach (``evaluate``)
-------------------------------------
When search reaches a quiet leaf, ``evaluate`` computes an **antisymmetric**
integer score (meaning ``eval(state, P2) == -eval(state, P1)``):
- Counts reserve pieces and visible on-board top pieces (giving on-board pieces
  slightly higher values than reserves).
- Iterates over every unobstructed winning line and skips lines that are
  combinatorially unblockable given the player's remaining Medium and Large
  gobblers.
- Awards line-progress scores weighted by how many opponent blockers sit on the
  line, plus extra bonuses for un-gobbleable Large anchors.
- Detects 1-away winning threats (accounting for whether the player actually
  has a large enough piece to complete the gap), awards large bonuses for
  single threats and multi-threat forks, and detects "pinning traps" where an
  opponent blocker sits directly over one of our pieces on a threatened square.
- Caches results in ``self.eval_cache`` normalized to Player 1's perspective.

4. Principal Optimization Techniques
------------------------------------
- **Bitboard Representation (``encode``):** Packs the entire 4x4x3 board into a
  single 96-bit Python integer (6 bits per cell: 2 bits each for Small, Medium,
  and Large slots), alongside 16-bit planar bitmasks (``mine``, ``theirs``,
  ``s0``, ``s1``, ``s2``, ``obstacle``) and 6-bit packed reserve integers.
- **Precomputed Lookup Tables (``__init__``):** Builds a 64-entry ``top`` stack
  decoder and 65,536-entry ``wins`` and ``near`` tables for every possible
  16-bit board occupancy mask, reducing win detection and 1-away threat lookup
  to O(1) array indexing.
- **Move Ordering & Pruning:** Combines TT move priority, threat-blocking
  bonuses, victim-size capture bonuses, dual killer moves, history scores,
  PVS zero-window probes, and LMR to maximize alpha-beta cutoffs.

5. Component Interaction & Numbered Execution Flow
--------------------------------------------------
1. ``__init__`` runs once per game: precomputes bitmasks, centrality scores,
   the 6-bit stack lookup table ``self.top``, and the ``wins`` / ``near``
   tables for all 16-bit occupancy patterns.
2. When the simulator asks for a move, ``step(board, reserves, player, opponent)``
   sets a 1.78-second wall-clock deadline, clears per-search killer moves, and
   halves prior-turn history scores so stale preferences gradually decay.
3. ``step`` calls ``encode`` to convert the NumPy arrays into compact bitboards
   and snapshots the current game rules (``ALLOW_MOVES``, ``WIN_LENGTH``) and
   obstacle-filtered line tables.
4. ``step`` calls ``winning_move`` for an instant O(1) win check. If a winning
   move exists at the root, it immediately returns that ``Move``.
5. Otherwise, ``step`` calls ``generate_raw`` to obtain a fallback move and
   ensure at least one legal move exists.
6. ``step`` enters the iterative-deepening loop (``depth = 1, 2, ...``), calling
   ``search`` with a full ``(-inf, +inf)`` window.
7. Inside ``search``, the engine checks the timeout, terminal win/loss/ply-cap
   conditions, the transposition table, and immediate wins; at ``depth == 0``
   it delegates to ``quiescence``, which uses ``generate_captures`` and
   ``evaluate``; at ``depth >= 1`` it tries the TT move first and then iterates
   over ``generate_ordered`` moves using PVS and Safe LMR.
8. When iterative deepening either proves a forced mate, reaches the game ply
   horizon, or catches ``SearchTimeout``, ``step`` converts the best completed
   internal move tuple ``(src, dest, size)`` into a ``helpers.Move`` object and
   returns it to the simulator.
"""

# ``from __future__ import annotations`` delays evaluation of type hints until
# runtime inspection, keeping module loading fast and avoiding forward-reference
# issues. (This file itself uses minimal annotations, and the import follows
# standard project convention.)
from __future__ import annotations

# ``inf`` represents positive mathematical infinity (and ``-inf`` negative
# infinity). It is used to initialize the unbounded alpha-beta search window
# ``(-inf, inf)`` at the root in ``step()`` and the initial worst-case score
# ``best_val = -inf`` in ``search()``.
from math import inf

# ``perf_counter`` provides a high-resolution monotonic wall-clock timer in
# seconds. Unlike ``time.time()``, it never jumps backward due to system clock
# adjustments, making it ideal for enforcing the strict 2.0-second turn limit.
from time import perf_counter

# ``constants`` holds game rules and engine limits such as ``BOARD_SIZE``,
# ``OBSTACLE``, ``ALLOW_MOVES``, ``WIN_LENGTH``, ``MAX_PLIES``, and
# ``STEP_TIME_LIMIT``. Importing the module (rather than copying individual
# values at import time) ensures ``step()`` always reads the live rule flags
# configured by the simulator.
import constants

# ``Agent`` is the abstract base class required by the tournament framework; it
# defines ``self.name``, ``self.autoplay``, and the ``step()`` interface.
from agents.agent import Agent

# ``LINES`` maps win lengths (3 or 4) to tuples of winning cell coordinates, and
# ``Move`` is the immutable dataclass that ``step()`` must return to the engine.
from helpers import LINES, Move

# ``register_agent`` is a class decorator that inserts this agent class into the
# simulator's global ``AGENT_REGISTRY`` dictionary under the given string key.
from store import register_agent

# ``MATE_SCORE`` is the base numerical score for a forced win (+MATE_SCORE) or
# forced loss (-MATE_SCORE). It is chosen to be orders of magnitude larger than
# any possible static heuristic evaluation from ``evaluate()`` so real mates
# always outweigh material or positional estimates. During search, the current
# ``ply`` is subtracted from ``MATE_SCORE`` so faster wins score higher than
# slower wins, and slower losses score higher (less negative) than faster ones.
MATE_SCORE = 10_000_000   # Base win/loss score; subtract ply so faster mates rank higher

# ``TABLE_LIMIT`` caps the intended maximum number of entries stored in the
# transposition table (2^18 = 262,144 entries) to keep memory usage comfortably
# below the framework's 500 MB per-agent memory limit.
# Note: See the comment near ``self.table[key] = ...`` in ``search()`` for a
# subtle quirk in how the original condition enforces (or fails to enforce) this cap.
TABLE_LIMIT = 262_144     # Max transposition table entries (~2^18)

# ``EVAL_CACHE_LIMIT`` caps the maximum number of cached static board
# evaluations in ``self.eval_cache`` (also 2^18 = 262,144 entries) to bound
# memory consumption across a full game.
EVAL_CACHE_LIMIT = 262_144  # Max cached static evaluations (~2^18)

# Transposition Table (TT) bound flags. In alpha-beta search, not every node
# yields an exact minimax value—many searches stop early due to pruning:
# - EXACT (0): The node's true minimax score fell strictly inside (alpha, beta),
#   so ``entry_value`` is exact for the recorded search depth.
# - LOWER (1): A beta cutoff (fail-high) occurred because a move scored >= beta;
#   the true minimax score is guaranteed to be AT LEAST ``entry_value``.
# - UPPER (2): No move improved alpha (fail-low, score <= initial_alpha);
#   the true minimax score is guaranteed to be AT MOST ``entry_value``.
EXACT, LOWER, UPPER = 0, 1, 2  # TT bounds: exact, fail-high lower bound (>= beta), fail-low upper bound (<= alpha)

# ``TIME_BUDGET`` is the target maximum wall-clock duration (in seconds) for a
# single ``step()`` call. Because ``constants.STEP_TIME_LIMIT`` is 2.0 seconds,
# budgeting 1.78 seconds leaves a ~220 millisecond cushion for Python overhead,
# periodic time-check intervals, and returning the final ``Move`` object.
TIME_BUDGET = 1.78        # Target search cap (s), leaving ~220ms buffer below 2.0s limit

# ``HB_WEIGHTS_4`` is a 2D lookup table used when ``WIN_LENGTH == 4``.
# It is indexed as ``HB_WEIGHTS_4[held_count][blocker_count]``, where:
# - ``held_count`` (0..4) is how many squares of a 4-cell line we currently own.
# - ``blocker_count`` (0..4) is how many squares of that same line are occupied
#   by the opponent's visible top pieces.
# Each additional opponent blocker attenuates the line's value by a factor of
# roughly 1 / 2.6 (~0.385), reflecting the extra tempo and larger pieces needed
# to gobble those blockers. Row 0 (no pieces held) and row 4 (already a terminal
# win, handled before evaluation) are all zeros, as are impossible combinations
# where ``held_count + blocker_count > 4``.
# Heuristic line score table [held_count][blocker_count] for WIN_LENGTH=4 (~2.6x decay per blocker)
HB_WEIGHTS_4 = (
    (0, 0, 0, 0, 0),
    (500, 192, 74, 28, 0),
    (2000, 770, 296, 0, 0),
    (6800, 2618, 0, 0, 0),
    (0, 0, 0, 0, 0),
)

# ``LINE_WEIGHTS_3`` and ``BLOCKER_FACTOR_3`` are the fallback scoring tables
# when the game is played under the ``WIN_LENGTH == 3`` rule variant.
# ``LINE_WEIGHTS_3[held_count]`` assigns base points for holding 1 or 2 squares
# of a 3-cell line (indices 0 and 3 are 0).
# ``BLOCKER_FACTOR_3[blocker_count]`` stores fixed-point attenuation multipliers
# scaled by 1000 (~0.385^b) so integer division ``// 1000`` avoids floating-point
# arithmetic. (Note: a 3-cell line with ``held >= 1`` can have at most 2
# blockers, so indices 3 and 4 of ``BLOCKER_FACTOR_3`` are unused in practice.)
# Fallback line weights & blocker attenuation (*1000 integer scale) if WIN_LENGTH=3
LINE_WEIGHTS_3 = (0, 600, 4200, 0)
BLOCKER_FACTOR_3 = (1000, 385, 148, 57, 22)


class SearchTimeout(Exception):
    """Custom exception raised when the per-move time budget is exhausted.

    Using an exception for timeout control avoids checking a boolean "aborted"
    flag after every single recursive call and every move loop iteration. When
    ``perf_counter() >= self.deadline`` is detected inside ``search()`` or
    ``quiescence()``, raising ``SearchTimeout`` immediately unwinds the entire
    call stack back to the ``try ... except SearchTimeout:`` block in ``step()``.
    """

    # Empty class body; inheriting from ``Exception`` provides all required
    # exception behavior with minimal instantiation overhead.
    pass


# Register this class with the framework under ``"student_agent_julia12"`` so
# the simulator can instantiate it by name. (Because the registration key is
# preserved identically here, importing both the original file and this
# commented copy in the same Python process would raise an ``AssertionError``.)
@register_agent("student_agent_julia12")
class StudentAgent(Agent):
    """High-speed PVS bitboard engine with Safe LMR and Horizon Threat Extensions.

    This class encapsulates all precomputed board geometry, bit-manipulation
    lookup tables, persistent search tables (transposition table, evaluation
    cache, history heuristic), and the recursive search/evaluation methods.
    """

    def __init__(self):
        """Initialize agent metadata, search caches, and O(1) bitboard tables.

        This constructor runs once at the start of a game (subject to
        ``constants.INIT_TIME_LIMIT`` of 30 seconds). It precomputes:
        - Coordinate mappings and 1-hot bitmasks for the 16 board cells.
        - Centrality weights for tie-breaking move ordering.
        - Bitmask representations of all winning lines for both 3-in-a-row and
          4-in-a-row rules.
        - A 64-entry lookup table (``self.top``) decoding any 6-bit cell stack.
        - Complete 65,536-entry win and 1-away threat tables (``self.wins`` and
          ``self.near``) across all 2^16 possible square-occupancy bitmasks.

        Side effects:
            Initializes all instance attributes on ``self``.
        """
        # Call the base ``Agent.__init__()`` to set default ``self.autoplay = True``
        # and initialize any base-class state before customizing ``self.name``.
        super().__init__()

        # Human-readable agent identifier displayed in simulator logs and UI.
        self.name = "StudentAgentJulia12"

        # Counts how many moves this agent instance has played in the current
        # game. Used in ``step()`` to compute the exact game ``ply`` number.
        self.turn_count = 0

        # Records the deepest iterative-deepening ply completed on the most
        # recent ``step()`` call (useful for diagnostics/debugging).
        self.completed_depth = 0

        # **Transposition Table (TT):**
        # Maps state key ``(code, stock, other_stock, player)`` to a 4-tuple
        # ``(depth, value, bound, best_move)``. Persisting this dictionary
        # across turns allows later moves to reuse deep subtrees already
        # explored on earlier turns.
        self.table = {}              # Transposition table: (code, stock, other_stock, player) -> entry

        # **Static Evaluation Cache:**
        # Maps Player-1-normalized state key ``(code, p1_stock, p2_stock)`` to
        # the integer score returned by ``evaluate()``. Because ``evaluate()``
        # is strictly antisymmetric, Player 2 hits simply negate the cached
        # Player 1 score, doubling effective cache utilization.
        self.eval_cache = {}         # Antisymmetric eval cache normalized to P1's perspective

        # **History Heuristic Tables:**
        # Two dictionaries (one for Player 1, one for Player 2) mapping a move
        # tuple ``(src, dest, size)`` to an integer score. Whenever a move
        # causes a beta cutoff during search, its score increases by ``depth**2``.
        # Moves that repeatedly cause cutoffs rise earlier in future move ordering.
        self.history = {1: {}, 2: {}}  # Cutoff history heuristic per player: move -> score

        # **Killer Move Heuristic Table:**
        # Maps search ``ply`` (integer depth from root) to a 2-tuple ``(k0, k1)``
        # storing the two most recent quiet or tactical moves that caused a beta
        # cutoff at that exact ply. Cleared at the start of every ``step()``
        # because ply indices shift by 2 each turn.
        self.killer_moves = {}       # Dual killer slots per ply: ply -> (k0, k1)

        # Node counter incremented on every entry to ``search()`` and
        # ``quiescence()`` so the deadline timer is checked periodically via
        # cheap bitmasks rather than on every single node.
        self.nodes = 0

        # Precompute a tuple of all 16 board coordinates in row-major order:
        # index 0 = (0, 0), index 1 = (0, 1), ..., index 15 = (3, 3).
        # Converting 2D (r, c) coordinates to a 1D index ``i = 4*r + c`` allows
        # the entire board to be manipulated with fast Python integer bitmasks.
        # Precompute 4x4 square coordinates, 1-hot bitmasks, and Manhattan centrality
        self.cells = tuple(
            (r, c) for r in range(constants.BOARD_SIZE)
            for c in range(constants.BOARD_SIZE)
        )

        # ``self.bits[i]`` is ``1 << i`` (a 16-bit integer with only bit ``i`` set),
        # enabling O(1) bitwise testing and setting of square ``i``.
        self.bits = tuple(1 << i for i in range(16))

        # ``self.full`` is ``0b1111111111111111`` (65,535), representing all 16
        # squares on the 4x4 board.
        self.full = (1 << 16) - 1  # All 16 squares set

        # ``self.centrality[i]`` computes the Manhattan distance from square ``i``
        # to the nearest edge of the 4x4 board:
        # - Corners (e.g., (0, 0)) -> 0 + 0 = 0
        # - Edge non-corners (e.g., (0, 1)) -> 0 + 1 = 1
        # - Center 2x2 squares ((1, 1), (1, 2), (2, 1), (2, 2)) -> 1 + 1 = 2
        # Central squares participate in more winning lines (row, column, and
        # diagonal) than edge squares, making centrality a strong tie-breaker.
        self.centrality = tuple(
            min(r, constants.BOARD_SIZE - 1 - r) + min(c, constants.BOARD_SIZE - 1 - c)
            for r, c in self.cells
        )

        # Temporary mapping from ``(r, c)`` tuple to linear index ``0..15`` used
        # solely to convert ``helpers.LINES`` coordinate lines into 16-bit masks.
        indexes = {cell: i for i, cell in enumerate(self.cells)}

        # ``self.lines`` maps each win length (3 or 4) to a tuple of 16-bit
        # integer bitmasks. Each bitmask has bits set for every cell in that
        # winning row, column, or diagonal.
        self.lines = {
            length: tuple(sum(self.bits[indexes[cell]] for cell in line) for line in lines)
            for length, lines in LINES.items()
        }

        # Build ``self.top``, a 64-entry lookup table decoding every possible
        # 6-bit stack value (0..63) of a single cell.
        # Each cell has 3 size slots (Small, Medium, Large), and each slot takes
        # 2 bits (0=empty, 1=Player 1, 2=Player 2, 3=obstacle). Packed as:
        #   stack = low | (mid << 2) | (high << 4)
        # Decode every 6-bit cell stack (low | mid<<2 | high<<4) -> (top_owner, top_size, below_stack)
        top_table = []

        # Iterate over all 2^6 = 64 possible 6-bit cell stack bit patterns.
        # For each stack, determine which piece is visible on top (the largest
        # non-empty slot), its owner, its size (0/1/2), and the 6-bit sub-stack
        # remaining underneath if that top piece were lifted away.
        for stack in range(64):
            # Extract the 2-bit owner codes for Large (high), Medium (mid), and Small (low).
            high, mid, low = (stack >> 4) & 3, (stack >> 2) & 3, stack & 3
            if high:
                # If a Large piece is present, it sits on top; clearing its top
                # 2 bits via ``stack & 15`` (0b001111) reveals the Low+Mid stack.
                owner, size, below = high, 2, stack & 15
            elif mid:
                # Otherwise, if a Medium piece is present, it is on top; clearing
                # everything above Low via ``stack & 3`` (0b000011) leaves Low.
                owner, size, below = mid, 1, stack & 3
            elif low:
                # Otherwise, a Small piece is on top with nothing underneath.
                owner, size, below = low, 0, 0
            else:
                # All three slots are 0: the cell is completely empty.
                # Note: ``owner == 0`` indicates empty; when calling code checks
                # ``top[stack]``, it must handle ``stack == 0`` specially if it
                # needs height ``-1`` rather than ``0`` (see ``evaluate``).
                owner = size = below = 0
            top_table.append((owner, size, below))
        # Freeze as an immutable tuple for slightly faster indexing than a list.
        self.top = tuple(top_table)

        # Precompute O(1) win-detection and 1-away threat tables over all
        # 2^16 = 65,536 possible 16-bit player-occupancy masks.
        # Precompute O(1) win & 1-away threat tables over all 2^16 occupancy masks
        self.wins = {}
        self.near = {}

        # Outer loop runs twice: once for win length 3 (24 lines) and once for
        # win length 4 (10 lines). This populates separate lookup tables so the
        # agent supports both rule configurations seamlessly.
        for length, lines in self.lines.items():
            # ``wins[mask]`` is 1 if ``mask`` contains at least one complete
            # winning line of ``length`` squares, or 0 otherwise.
            wins = bytearray(self.full + 1)

            # ``near[mask]`` is a list of ``(line, gap)`` pairs where ``mask``
            # contains every square of ``line`` EXCEPT the single 1-bit square
            # ``gap``.
            near = [[] for _ in wins]

            # Iterate over every winning line bitmask for this ``length``.
            for line in lines:
                # ``extras`` holds the bitmask of all board squares NOT in ``line``
                # (12 squares for length 4; 13 squares for length 3).
                extras = self.full ^ line
                rest = extras

                # **Subset Enumeration Bit-Trick:**
                # ``rest = (rest - 1) & extras`` visits every subset of ``extras``
                # exactly once in strictly decreasing numerical order, ending at
                # ``rest == 0``.
                # Why this is necessary: a player who completes ``line`` (or is
                # 1 square away from ``line``) will typically also own other
                # unrelated pieces elsewhere on the board (``rest``). Recording
                # every ``line | rest`` ensures O(1) lookup regardless of what
                # extra pieces the player has on non-line squares.
                # Enumerate all subsets of non-line squares containing this winning line
                while True:
                    # Any occupancy mask ``line | rest`` contains every square
                    # of ``line``, so it is an immediate winning occupancy.
                    wins[line | rest] = 1

                    # Now iterate over each square inside ``line`` to treat it
                    # as the single missing ``gap`` of a 1-away threat.
                    gaps = line
                    # Record each single-gap configuration (line minus one square)
                    while gaps:
                        # ``gaps & -gaps`` isolates the lowest set bit of ``gaps``
                        # (in two's complement arithmetic, ``-x == ~x + 1``, which
                        # flips all bits below the lowest 1-bit and preserves only
                        # that lowest 1-bit).
                        gap = gaps & -gaps
                        # Clear that processed bit from ``gaps`` via XOR.
                        gaps ^= gap
                        # ``(line ^ gap) | rest`` has all squares of ``line`` except
                        # ``gap``, plus the subset ``rest`` of non-line squares.
                        # Note: ``gap`` is guaranteed to be 0 in this key, meaning
                        # ``near[mine]`` only includes threats where ``mine`` does
                        # NOT already occupy ``gap``.
                        near[(line ^ gap) | rest].append((line, gap))

                    # Terminate once the empty subset (``rest == 0``) is processed;
                    # otherwise ``(0 - 1) & extras`` would wrap back to ``extras``.
                    if not rest:
                        break
                    rest = (rest - 1) & extras
            self.wins[length] = wins
            self.near[length] = near

    # ------------------------------------------------------------------
    # State Encoding & O(1) Immediate Win Check
    # ------------------------------------------------------------------
    def encode(self, board, reserves, player):
        """Pack the NumPy board and reserves into compact bitboard integers.

        This method translates the framework's ``(4, 4, 3)`` NumPy board array
        and ``(3, 3)`` reserve array once per turn into pure-Python integers
        that the recursive search can update in nanoseconds using bitwise logic.

        Parameters:
            board (np.ndarray): Shape (4, 4, 3) int8 board state where
                ``board[r, c, s]`` is 0 (empty), 1 (P1), 2 (P2), or 3 (obstacle).
            reserves (np.ndarray): Shape (3, 3) int8 array where
                ``reserves[p, s]`` is player ``p``'s remaining reserve count of
                size ``s``.
            player (int): The active root player (1 or 2).

        Returns:
            tuple: ``(code, obstacle, mine, theirs, (s0, s1, s2), stocks)`` where:
                - ``code`` (int): 96-bit integer encoding all 16 cell stacks
                  (6 bits per cell: bits 0..1=S, 2..3=M, 4..5=L).
                - ``obstacle`` (int): 16-bit mask of obstacle cell(s).
                - ``mine`` (int): 16-bit mask of cells topped by ``player``.
                - ``theirs`` (int): 16-bit mask of cells topped by ``3 - player``.
                - ``(s0, s1, s2)`` (tuple[int, int, int]): 16-bit planar masks
                  indicating cells whose *visible top* piece is Small, Medium,
                  or Large respectively.
                - ``stocks`` (tuple[int, int]): ``(my_stock, opp_stock)``, each
                  a 6-bit integer packing ``S | (M << 2) | (L << 4)``.
        """
        # Initialize all accumulator bitmasks to zero.
        code = obstacle = mine = theirs = s0 = s1 = s2 = 0
        bits = self.bits
        top = self.top

        # Convert ``board`` once with ``board.tolist()`` because indexing nested
        # Python lists is much faster than repeated NumPy element indexing.
        # Flatten the 4x4 grid in row-major order so index ``i`` matches
        # ``self.cells[i]`` and ``self.bits[i]``.
        for i, stack in enumerate(cell for row in board.tolist() for cell in row):
            low, mid, high = stack
            # Pack the three 2-bit slot values into a 6-bit integer (0..63).
            packed = low | (mid << 2) | (high << 4)  # 6 bits per cell: 2 bits per size
            # Place this cell's 6 bits into bits [6*i : 6*i + 6] of ``code``.
            code |= packed << (6 * i)
            bit = bits[i]

            # In this game, an obstacle cell has ``constants.OBSTACLE`` (3) in
            # all three size slots. Check it first so it is never mistakenly
            # recorded in ``mine``, ``theirs``, or ``s0/s1/s2``.
            if low == constants.OBSTACLE:
                obstacle |= bit
                continue

            # Look up the visible top piece of this 6-bit cell stack in O(1).
            owner, size, _ = top[packed]
            if owner:
                # Record which size is visible on top of cell ``i``.
                if size == 0:
                    s0 |= bit
                elif size == 1:
                    s1 |= bit
                else:
                    s2 |= bit
                # Record which player currently controls cell ``i``.
                if owner == player:
                    mine |= bit
                else:
                    theirs |= bit

        # Pack each player's (Small, Medium, Large) reserve counts (each 0..3,
        # fitting in 2 bits) into a 6-bit integer. Ordered as ``(player, opp)``
        # so ``stocks[0]`` always belongs to the side to move at the root.
        # Pack (S, M, L) reserve counts (0..3) into 6 bits per player
        stocks = tuple(
            sum(int(reserves[p, s]) << (2 * s) for s in range(3))
            for p in (player, 3 - player)
        )
        return code, obstacle, mine, theirs, (s0, s1, s2), stocks

    def winning_move(self, code, mine, theirs, sizes, stock, player):
        """Find an immediate legal mate-in-1 move for ``player`` in O(1) lookup time.

        Rather than generating all moves and simulating every single one to
        check for a win, this method inspects only the precomputed 1-away lines
        in ``self.active_near[mine]`` and checks whether ``player`` has either
        a reserve piece or a non-self-defeating board piece large enough to
        occupy the single missing square ``gap``.

        Parameters:
            code (int): 96-bit packed board state.
            mine (int): 16-bit mask of squares currently topped by ``player``.
            theirs (int): 16-bit mask of squares currently topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece size masks.
            stock (int): 6-bit packed reserve counts for ``player``.
            player (int): Player ID (1 or 2) whose immediate win is tested.

        Returns:
            tuple[int, int, int] | None: ``(src, dest, size)`` for the first
                legal winning move found (with ``src == -1`` for a reserve
                placement), or ``None`` if ``player`` has no immediate win.

        Note:
            This function returns only the *first* winning move it finds. When
            used in ``search()`` to detect an opponent's threat (``opponent_threat``),
            any additional simultaneous winning threats are not returned here.
        """
        obstacle = self.obstacle
        top = self.top
        allow_moves = self.allow_moves
        active_wins = self.active_wins

        # Iterate over every ``(line, gap)`` pair where ``mine`` already owns
        # ``WIN_LENGTH - 1`` squares of ``line`` and only ``gap`` is missing.
        # Because ``self.active_near`` is indexed by ``mine``, this avoids
        # scanning all lines on every node.
        for line, gap in self.active_near[mine]:
            # If the missing square is the impassable obstacle, this line can
            # never be completed (though ``active_lines`` filters obstacles in
            # ``evaluate``, ``active_near`` is built over all lines of ``WIN_LENGTH``).
            if gap & obstacle:
                continue

            # Convert the 1-hot bitmask ``gap = 1 << dest`` to cell index 0..15.
            dest = gap.bit_length() - 1
            # Extract the 6-bit stack currently at ``dest``.
            stack = (code >> (6 * dest)) & 63
            # Determine the smallest piece size allowed on ``dest``:
            # - If ``stack != 0``, we must strictly exceed the current top size
            #   (``top[stack][1] + 1``). If a Large (2) is already on ``dest``,
            #   ``lowest == 3``, so the loop ``range(3, 3)`` below is empty.
            # - If ``stack == 0`` (empty cell), any size >= 0 is legal.
            lowest = top[stack][1] + 1 if stack else 0  # Minimum piece size needed to occupy/gobble dest

            # Try every valid piece size from ``lowest`` up to Large (2).
            for size in range(lowest, 3):
                # Check whether ``player`` has at least one piece of ``size`` in
                # reserve. Placing from reserve never uncovers anything on the
                # board, so it can never accidentally expose an opponent win.
                # Reserve drop never uncovers an opponent line underneath
                if (stock >> (2 * size)) & 3:
                    return -1, dest, size

                # If no reserve piece of ``size`` is available, check board moves
                # (only when the current rule flag ``ALLOW_MOVES`` permits them).
                if allow_moves:
                    # Find all squares currently topped by ``player``'s piece of ``size``.
                    sources = mine & sizes[size]
                    # Iterate over each candidate source piece using lowest-set-bit extraction.
                    while sources:
                        bit = sources & -sources
                        sources ^= bit
                        src = bit.bit_length() - 1

                        # Extract only the slots STRICTLY BELOW ``size`` at ``src``.
                        # ``(1 << (2 * size)) - 1`` yields:
                        # - size 0 -> 0b0000 (0)
                        # - size 1 -> 0b0011 (3, keeping Low)
                        # - size 2 -> 0b1111 (15, keeping Low and Mid)
                        below = (code >> (6 * src)) & ((1 << (2 * size)) - 1)
                        # Check who owns the piece directly revealed beneath ``src``.
                        revealed = top[below][0]

                        # If lifting our piece uncovers another one of our own
                        # pieces at ``src``, then ``src`` remains ours AND we
                        # occupy ``dest``—so ``line`` is completed even if
                        # ``src`` itself lies on ``line``!
                        if revealed == player:
                            return src, dest, size  # Uncovering our own piece keeps src controlled

                        # Otherwise, lifting ``src`` leaves ``src`` empty or
                        # controlled by the opponent. If ``src`` is part of
                        # ``line``, moving off it breaks the line we are trying
                        # to complete, so skip this source.
                        if bit & line:
                            continue  # Moving a piece off its own near-line breaks the 4-in-a-row

                        # By Goblet Gobblers rules, if lifting ``src`` uncovers
                        # an opponent's piece (``revealed != 0`` and ``!= player``)
                        # that completes an opponent winning line, the opponent wins
                        # immediately—even if our move also finished ``line``.
                        # ``(theirs & ~gap) | bit`` models opponent control after
                        # we cover ``dest`` (removing ``gap``) and expose ``src`` (adding ``bit``).
                        # Legal iff uncovering `below` doesn't complete an opponent win at `src`
                        if not revealed or not active_wins[(theirs & ~gap) | bit]:
                            return src, dest, size
        return None

    # ------------------------------------------------------------------
    # Fast Cached Combinatorial Evaluation
    # ------------------------------------------------------------------
    def evaluate(self, code, mine, theirs, sizes, stock, other_stock, player):
        """Compute an antisymmetric heuristic score from ``player``'s perspective.

        This static evaluation function estimates how favorable a non-terminal
        position is without performing further search. It balances:
        1. Material (reserves + slightly higher-valued on-board top pieces).
        2. Active line potential (weighted by pieces held and attenuated by
           opponent blockers, skipping lines that cannot be unblocked).
        3. Large-piece anchors on live lines (immune to being gobbled).
        4. Immediate 1-away threats (if a large enough attacker exists) and
           double-threat forks.
        5. Pinning traps (where an opponent blocker sits directly atop one of
           our pieces on a 1-away line).

        Parameters:
            code (int): 96-bit packed board state.
            mine (int): 16-bit mask of squares topped by ``player``.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece size masks.
            stock (int): 6-bit packed reserves of ``player``.
            other_stock (int): 6-bit packed reserves of opponent.
            player (int): Perspective player (1 or 2).

        Returns:
            int: Positive if ``player`` is favored, negative if opponent is
                favored, 0 if balanced. Strictly antisymmetric between players.

        Side effects:
            Caches newly computed scores in ``self.eval_cache`` (normalized to
            Player 1) up to ``EVAL_CACHE_LIMIT``.
        """
        # Normalize the cache key to Player 1's perspective:
        # (code, P1_stock, P2_stock). Because there is no side-to-move tempo
        # bonus in the formula below, ``eval(state, P2) == -eval(state, P1)``.
        # Normalize cache key to Player 1's view; negate on Player 2 hit
        cache_key = (code, stock, other_stock) if player == 1 else (code, other_stock, stock)
        cached = self.eval_cache.get(cache_key)
        if cached is not None:
            # Return cached P1 score directly for P1, or negated for P2.
            return cached if player == 1 else -cached

        total = 0
        s0, s1, s2 = sizes
        allow_moves = self.allow_moves
        top = self.top
        active_lines = self.active_lines
        win_len = self.win_length

        # Evaluate both players symmetrically using the exact same scoring loop:
        # First pass (sign = +1): ``player``'s score.
        # Second pass (sign = -1): opponent's score, subtracted from ``total``.
        # Evaluate both players identically (mine - theirs)
        for owned, opposing, reserve, side, sign in (
            (mine, theirs, stock, player, 1),
            (theirs, mine, other_stock, 3 - player, -1),
        ):
            # Unpack 2-bit reserve counts (0..3) for Small, Medium, and Large.
            res_small = reserve & 3
            res_med = (reserve >> 2) & 3
            res_large = reserve >> 4

            # Count visible top pieces controlled on the board by size using
            # Python's fast C-level population count ``bit_count()``.
            # Visible top pieces controlled on the board by size
            c0 = (owned & s0).bit_count()
            c1 = (owned & s1).bit_count()
            c2 = (owned & s2).bit_count()

            # Compute material score:
            # - Reserves: S=100, M=220, L=480
            # - Board top pieces: S=140, M=320, L=600
            # On-board pieces receive a premium over reserves because they
            # actively contest lines and represent invested tempo.
            # Reserve material + active board-top premiums
            score = (
                100 * res_small + 220 * res_med + 480 * res_large
                + 140 * c0 + 320 * c1 + 600 * c2
            )

            # Bitmask of distinct destination squares where ``side`` currently
            # threatens to complete a winning line in one move.
            threats = 0

            # Compute the maximum number of Large and Medium gobblers ``side``
            # can deploy to clear opponent blockers. When board moves are
            # disallowed, only reserve pieces can gobble blockers.
            # Note: ``avail_large`` is exact because Large pieces can never be
            # buried underneath anything, whereas ``avail_med`` counts only
            # reserves + visible top Mediums (ignoring Mediums buried under Larges).
            # Max attackers available to gobble opponent blockers on a line
            avail_large = res_large + (c2 if allow_moves else 0)
            avail_med = res_med + (c1 if allow_moves else 0)

            # Inspect every unobstructed winning line on the board.
            for line in active_lines:
                # Squares of ``line`` currently controlled on top by ``side``.
                held = owned & line
                # Skip lines where ``side`` holds zero pieces (no progress yet).
                if not held:
                    continue

                # Squares of ``line`` not yet controlled by ``side``.
                gaps = line ^ held
                # Squares of ``line`` currently occupied on top by the opponent.
                blockers = opposing & gaps

                # **Combinatorial Unblockability Pruning:**
                # If ``side`` lacks the necessary Large/Medium pieces to cover
                # the opponent's blockers on this line, this line cannot be
                # won by direct gobbling, so award it zero points.
                # Note: When ``allow_moves`` is True, an opponent could in
                # theory later move a Large blocker away voluntarily or under
                # zugzwang, so skipping ``blockers & s2`` is a practical heuristic
                # approximation rather than a mathematical impossibility proof.
                # Combinatorial unblockability pruning: skip lines permanently blocked
                if blockers & s2:
                    continue  # Large blockers can never be gobbled
                med_blockers = (blockers & s1).bit_count()
                if med_blockers > avail_large:
                    continue  # Too many Medium blockers for our Large supply
                small_blockers = (blockers & s0).bit_count()
                if med_blockers + small_blockers > avail_large + avail_med:
                    continue  # Total blockers exceed combined M+L gobblers

                # Add positional line score according to the active ``WIN_LENGTH``.
                if win_len == 4:
                    score += HB_WEIGHTS_4[held.bit_count()][blockers.bit_count()]
                    score += 350 * (held & s2).bit_count()  # Extra bonus for Large anchors on live lines
                else:
                    val = LINE_WEIGHTS_3[held.bit_count()] + 450 * (held & s2).bit_count()
                    score += (val * BLOCKER_FACTOR_3[blockers.bit_count()]) // 1000

                # **Single-Gap Threat & Pinning Trap Check:**
                # ``gaps & (gaps - 1) == 0`` is a classic bit-trick that is True
                # if and only if ``gaps`` has at most 1 bit set; combined with
                # ``and gaps``, it tests whether ``gaps`` has *exactly* 1 bit
                # set (i.e., ``side`` is 1 square away from completing ``line``).
                # Single-gap check: gaps & (gaps - 1) == 0 tests exact 1-bit popcount
                if not (gaps & (gaps - 1)) and gaps:
                    dest = gaps.bit_length() - 1
                    ds = (code >> (6 * dest)) & 63
                    # Height of top piece at ``dest`` (0, 1, or 2), or -1 if empty.
                    dh = top[ds][1] if ds else -1  # Top piece height at gap (-1 if empty)
                    # Largest piece size currently available in ``side``'s reserve.
                    lr = 2 if res_large else (1 if res_med else (0 if res_small else -1))

                    # ``ct`` ("can threaten") is True if ``side`` actually has a
                    # piece strictly larger than ``dh`` to drop/move onto ``dest``.
                    # Check if a reserve or off-line board piece can strictly cover `dh`
                    ct = lr > dh
                    if not ct and allow_moves:
                        # No reserve piece is large enough; check whether ``side``
                        # has a visible board piece strictly larger than ``dh``
                        # located OFF this ``line`` (moving a piece *on* ``line``
                        # would usually break the 1-away line itself).
                        for mask in sizes[dh + 1:]:
                            if owned & ~line & mask:
                                ct = True
                                break
                    if ct:
                        # OR-ing into ``threats`` deduplicates threats aimed at
                        # the same ``dest`` square along multiple lines, since
                        # one defensive move on ``dest`` blocks all of them.
                        threats |= gaps

                    # **Pinning Trap Bonus:**
                    # If the single gap has an opponent blocker (``blockers != 0``)
                    # and board moves are enabled, inspect what lies directly
                    # beneath that opponent piece. If ``side``'s own piece is
                    # buried right underneath, that opponent piece is "pinned"—
                    # moving it away immediately uncovers a winning line for ``side``.
                    # Pinning trap bonus: gap blocker sits directly over our own piece
                    if blockers and allow_moves:
                        below = ds & ((1 << (2 * dh)) - 1)
                        if top[below][0] == side:
                            score += 2400

            # Award threat bonuses based on the count of *distinct* threatened cells.
            # Having 2 or more distinct threat squares (a "fork") is usually
            # decisive because the opponent can typically block only one per turn.
            # Multi-threat fork bonus (>=2 distinct threat cells) vs single threat
            tc = threats.bit_count()
            if tc >= 2:
                score += 12000
            elif tc == 1:
                score += 4200
            total += sign * score

        # Cache the P1-normalized result if the cache has not reached its cap.
        if len(self.eval_cache) < EVAL_CACHE_LIMIT:
            self.eval_cache[cache_key] = total if player == 1 else -total
        return total

    # ------------------------------------------------------------------
    # Move Generation
    # ------------------------------------------------------------------
    def generate_captures(self, mine, theirs, sizes, stock):
        """Generate MVV-LVA-ordered opponent-gobbling captures for quiescence search.

        To keep quiescence search fast and bounded, only moves that cover an
        *opponent's* visible piece are generated. Quiet moves onto empty squares
        and self-covers (covering one's own piece) are excluded.

        Parameters:
            mine (int): 16-bit mask of squares topped by current player.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece size masks.
            stock (int): 6-bit packed reserves of current player.

        Returns:
            list[tuple[int, int, int, int]]: List of ``(priority, src, dest, size)``
                tuples sorted descending by ``priority``, where ``src == -1``
                denotes a reserve placement.

        Heuristics:
            Uses an MVV-LVA-inspired (Most Valuable Victim - Least Valuable
            Attacker) priority key:
            ``(victim_size << 8) + (64 if reserve) + (centrality << 2) + (2 - size)``.
            Gobbling a Medium victim outranks gobbling a Small victim; reserve
            drops outrank board shuffles; central destinations beat edges; and
            using a Medium attacker beats spending a Large attacker when both
            can capture the same Small piece.
        """
        moves = []
        s0, s1, _ = sizes
        # Separate opponent visible Smalls and Mediums (Large pieces cannot be gobbled).
        opp_s0, opp_s1 = theirs & s0, theirs & s1
        # Valid capture targets indexed by attacker ``size``:
        # index 0 (Small): none; index 1 (Medium): opp_s0; index 2 (Large): opp_s0 | opp_s1.
        targets_by_size = (0, opp_s0, opp_s0 | opp_s1)  # Medium hits Small; Large hits S or M
        allow_moves = self.allow_moves
        centrality = self.centrality

        # Only Large (2) and Medium (1) pieces can gobble opponent pieces.
        for size in (2, 1):
            targets = targets_by_size[size]
            # Skip this attacker size immediately if no valid opponent targets exist.
            if not targets:
                continue
            # All friendly top pieces of ``size`` eligible to move (if board moves allowed).
            sources = mine & sizes[size] if allow_moves else 0
            # Non-zero if current player has at least one reserve piece of ``size``.
            place = (stock >> (2 * size)) & 3
            rem_targets = targets

            # Iterate over every valid opponent target square bit.
            while rem_targets:
                gap = rem_targets & -rem_targets
                rem_targets ^= gap
                dest = gap.bit_length() - 1
                # Determine victim size: 1 if opponent Medium, else 0 (Small).
                victim_size = 1 if (gap & opp_s1) else 0

                # Sort priority: victim size >> reserve bonus (+64) >> centrality >> smaller attacker
                if place:
                    # Emit reserve gobble (src = -1) with +64 priority bonus.
                    moves.append(((victim_size << 8) + 64 + (centrality[dest] << 2) + (2 - size), -1, dest, size))

                # Emit one board-move gobble for each friendly piece of ``size``.
                # Note: ``sources`` cannot overlap ``targets`` because ``mine``
                # and ``theirs`` are disjoint, so ``src != dest`` is guaranteed.
                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    moves.append(((victim_size << 8) + (centrality[dest] << 2) + (2 - size), bit.bit_length() - 1, dest, size))

        # Sort only when there are 2 or more captures to avoid unnecessary work.
        if len(moves) > 1:
            moves.sort(reverse=True)
        return moves

    def generate_ordered(self, mine, theirs, sizes, stock, threat, k0, k1, history_map, exclude=None):
        """Generate and heuristically order all remaining pseudo-legal moves.

        **Move Ordering** is critical to alpha-beta pruning efficiency: exploring
        the strongest moves first produces tighter alpha/beta bounds earlier,
        dramatically increasing cutoffs and shrinking the effective branching
        factor (often from ~b^d down toward ~b^(d/2) in the ideal case).

        Parameters:
            mine (int): 16-bit mask of squares topped by current player.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece size masks.
            stock (int): 6-bit packed reserves of current player.
            threat (tuple[int, int, int] | None): An immediate winning move
                ``(src, dest, size)`` available to the opponent, or ``None``.
            k0 (tuple[int, int, int] | None): Primary killer move at this ply.
            k1 (tuple[int, int, int] | None): Secondary killer move at this ply.
            history_map (dict): Move-to-score map for the current player's
                history heuristic.
            exclude (tuple[int, int, int] | None): Transposition table preferred
                move already tested in Stage 1 of ``search()``, skipped here so
                it is not searched twice.

        Returns:
            list[tuple[int, int, int]]: Ordered list of ``(src, dest, size)``
                moves sorted from highest heuristic priority to lowest.
        """
        s0, s1, s2 = sizes
        # Initialize ``destinations`` to empty, unobstructed squares:
        # ``open_squares`` excludes the obstacle, and ``~(s0 | s1 | s2)`` excludes
        # every occupied square. Small pieces (size=0) can only land here.
        # Small (size=0) can only land on empty unobstructed squares
        destinations = self.open_squares & ~(s0 | s1 | s2)
        allow_moves = self.allow_moves
        centrality = self.centrality

        # Unpack the opponent's threat destination (and source, if it's a board
        # move rather than a reserve placement where ``threat_src == -1``).
        threat_dest = threat[1] if threat is not None else -1
        threat_src = threat[0] if threat is not None else -1

        scored = []
        # Loop over piece sizes 0 (Small), 1 (Medium), 2 (Large).
        # At the bottom of each iteration, ``destinations |= sizes[size]`` adds
        # squares topped by the current size so the next larger size can gobble them.
        for size in range(3):
            sources = mine & sizes[size] if allow_moves else 0
            place = (stock >> (2 * size)) & 3
            targets = destinations

            # Iterate over every legal destination square for this piece ``size``.
            while targets:
                gap = targets & -targets
                targets ^= gap
                dest = gap.bit_length() - 1

                # A move that lands on ``threat_dest`` (blocking/occupying the
                # winning gap) or on ``threat_src`` (covering the piece the
                # opponent needs to move) directly counters the opponent's threat.
                # Prioritize blocking opponent's 1-away threat, then opponent gobbles; penalize self-covers
                is_threat_block = (dest == threat_dest or dest == threat_src)

                # Assign capture/cover tier bonus based on who currently tops ``dest``.
                if gap & theirs:
                    # Gobbling an opponent Medium (s1) scores higher than Small (s0).
                    victim_bonus = 90_000 if (gap & s1) else 75_000
                elif gap & mine:
                    # Covering our own piece wastes active board material unless
                    # tactically forced, so penalize self-covers heavily.
                    victim_bonus = -25_000
                else:
                    # Empty square placement/move.
                    victim_bonus = 0

                # Base destination score shared by all moves landing on ``dest``
                # with a piece of ``size``.
                base = (2_000_000 if is_threat_block else 0) + victim_bonus + centrality[dest] * 200 + size * 100

                # If we have a reserve piece of ``size``, score the reserve drop.
                if place:
                    m = (-1, dest, size)
                    # Skip if ``m`` was already searched as the TT preferred move.
                    if m != exclude:
                        # Reserve placements get +8,000 over board shuffles plus
                        # any accumulated history score and dual killer bonuses.
                        sc = base + 8_000 + history_map.get(m, 0)  # Prefer reserve drops over shuffles
                        if m == k0:
                            sc += 1_000_000
                        elif m == k1:
                            sc += 500_000
                        scored.append((sc, m))

                # For each friendly top piece of ``size``, score moving it to ``dest``.
                # Note: ``src != dest`` is guaranteed because ``sources`` only has
                # pieces of ``size``, while ``destinations`` only has empty squares
                # and pieces of size strictly less than ``size``.
                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    m = (bit.bit_length() - 1, dest, size)
                    if m != exclude:
                        sc = base + history_map.get(m, 0)
                        if m == k0:
                            sc += 1_000_000
                        elif m == k1:
                            sc += 500_000
                        scored.append((sc, m))

            # Expand valid destinations to include squares topped by ``size``
            # before the next loop iteration processes ``size + 1``.
            # Larger size (size+1) may also gobble current-size top pieces
            destinations |= sizes[size]

        # Sort moves descending by heuristic priority and return just the moves.
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    def generate_raw(self, mine, sizes, stock):
        """Return an unordered list of all pseudo-legal ``(src, dest, size)`` moves.

        Used only where move ordering is unnecessary:
        1. At the root in ``step()`` to detect a no-move position and provide a
           safe fallback move if depth 1 ever times out.
        2. In ``search()`` when ``allow_moves`` is ``False`` and the current
           player has no moves, to test whether the opponent also has no moves
           (stalemate draw) or the current player simply passes.

        Parameters:
            mine (int): 16-bit mask of squares topped by the player.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece size masks.
            stock (int): 6-bit packed reserves of the player.

        Returns:
            list[tuple[int, int, int]]: Unordered list of ``(src, dest, size)``
                moves, with ``src == -1`` for reserve placements.
        """
        moves = []
        s0, s1, s2 = sizes
        # Empty unobstructed squares for Small pieces (size 0).
        destinations = self.open_squares & ~(s0 | s1 | s2)
        allow_moves = self.allow_moves

        # Incrementally build legal destinations for size 0, then 1, then 2.
        for size in range(3):
            sources = mine & sizes[size] if allow_moves else 0
            place = (stock >> (2 * size)) & 3
            targets = destinations
            while targets:
                gap = targets & -targets
                targets ^= gap
                dest = gap.bit_length() - 1
                if place:
                    moves.append((-1, dest, size))
                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    moves.append((bit.bit_length() - 1, dest, size))
            # Allow ``size + 1`` in the next iteration to cover ``size`` pieces.
            destinations |= sizes[size]
        return moves

    # ------------------------------------------------------------------
    # Quiescence & PVS with Safe LMR + Threat Extensions
    # ------------------------------------------------------------------
    def quiescence(self, code, mine, theirs, sizes, stock, other_stock, player, ply, alpha, beta, q_depth=2):
        """Perform bounded quiescence search over opponent-gobbling captures.

        **The Horizon Effect & Quiescence Search:**
        A fixed-depth search that stops abruptly at ``depth == 0`` suffers from
        the *horizon effect*: if the last move at depth 1 gobbled an opponent
        piece, the static evaluator sees an immediate advantage without seeing
        that the opponent can immediately gobble back on the very next ply.
        Quiescence search extends past ``depth == 0`` along tactical capture
        lines (up to ``q_depth=2`` plies here) until no further captures improve
        the score or the capture horizon is reached.

        **Negamax Convention:**
        Rather than separate ``min`` and ``max`` functions, Negamax uses a
        single function returning the score from the *current* player's point
        of view, relying on ``score(A) == -score(B)`` in zero-sum games. When
        recursing to the opponent, bounds flip and negate: ``(-beta, -alpha)``,
        and the child's return value is negated.

        Parameters:
            code (int): 96-bit packed board state.
            mine (int): 16-bit mask of squares topped by ``player``.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece size masks.
            stock (int): 6-bit packed reserves of ``player``.
            other_stock (int): 6-bit packed reserves of opponent.
            player (int): Side to move at this quiescence node (1 or 2).
            ply (int): Current ply distance from game start (used for mate scoring).
            alpha (int | float): Lower bound—best score ``player`` can guarantee.
            beta (int | float): Upper bound—score above which opponent would have
                avoided entering this node (causing a beta cutoff).
            q_depth (int): Remaining quiescence capture plies allowed (default 2).

        Returns:
            int | float: Quiescence score from ``player``'s perspective.

        Raises:
            SearchTimeout: If ``perf_counter() >= self.deadline`` on a periodic
                node-count check.
        """
        # Count every visited quiescence node and check the deadline every 128
        # nodes (``(nodes & 127) == 0``) to amortize timer syscall overhead.
        self.nodes += 1
        if (self.nodes & 127) == 0 and perf_counter() >= self.deadline:
            raise SearchTimeout

        # Check terminal winning-line conditions before evaluating.
        mate = MATE_SCORE - ply
        if self.active_wins[mine]:
            return mate
        if self.active_wins[theirs]:
            return -mate

        # **Stand-Pat Baseline:**
        # In quiescence search, the player is NOT forced to make a capture; we
        # assume they have at least one quiet (non-gobble) move that preserves
        # roughly the static evaluation ``stand_pat``.
        # Stand-pat baseline: assuming player has at least a non-capture quiet alternative
        stand_pat = self.evaluate(code, mine, theirs, sizes, stock, other_stock, player)
        if stand_pat >= beta:
            # Fail-high (beta cutoff): even without capturing, the position is
            # already >= beta, so the opponent would not let us reach here.
            return beta
        if stand_pat > alpha:
            # Raise the guaranteed floor ``alpha`` to ``stand_pat`` so we only
            # accept captures that beat standing pat.
            alpha = stand_pat

        # Stop extending captures once the quiescence depth cap (2 plies) hits 0.
        # Note: returning ``stand_pat`` here when ``stand_pat <= alpha`` returns a
        # fail-soft-like value <= alpha (whereas line 497 returns ``alpha``);
        # both behave identically at the parent because any score <= alpha fails low.
        if q_depth <= 0:
            return stand_pat

        # Generate MVV-LVA sorted opponent-gobbling captures only.
        tactical_moves = self.generate_captures(mine, theirs, sizes, stock)
        if not tactical_moves:
            # Position is already tactically quiet; return static evaluation.
            return stand_pat

        s0, s1, s2 = sizes
        opp = 3 - player
        bits = self.bits
        top = self.top
        active_wins = self.active_wins

        # Explore each tactical capture in priority order.
        for _, src, dest, size in tactical_moves:
            # Update the destination cell's top-piece size bitmasks ``cs0/cs1/cs2``
            # by clearing ``dest_bit`` from all three masks, then setting it in
            # the mask for ``size``.
            # Update destination top mask & packed stack bits
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
            if size == 0:
                cs0 |= dest_bit
            elif size == 1:
                cs1 |= dest_bit
            else:
                cs2 |= dest_bit

            # Place ``player`` (1 or 2) into the 2-bit slot for ``size`` at ``dest``.
            # Bitwise OR works because ``dest`` was previously empty or held a
            # strictly smaller piece, so the 2 bits for ``size`` at ``dest`` are 00.
            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            # ``dest`` was an opponent square, so remove it from opponent ownership.
            child_theirs = theirs & not_dest
            remaining = stock

            if src < 0:
                # Reserve placement: decrement the 2-bit reserve count for ``size``.
                remaining -= 1 << (2 * size)  # Decrement reserve count for size
            else:
                # Board move: lift the piece from ``src`` and update whatever is
                # uncovered underneath.
                # Lift piece from `src` and reveal whatever lies underneath
                source_bit = bits[src]
                # XOR with ``player`` clears those 2 bits back to 00 since
                # ``player`` previously occupied that slot at ``src``.
                child_code ^= player << (6 * src + 2 * size)
                if size == 0:
                    cs0 ^= source_bit
                elif size == 1:
                    cs1 ^= source_bit
                else:
                    cs2 ^= source_bit

                # Decode the 6-bit stack now exposed at ``src``.
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = top[old_stack]
                if revealed != player:
                    # ``src`` is no longer topped by ``player``.
                    child_mine ^= source_bit
                    if revealed:
                        # An opponent piece was uncovered underneath at ``src``.
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            # Uncovering an opponent winning line loses immediately;
                            # skip this suicidal capture in quiescence (relying on
                            # stand-pat to represent non-suicidal quiet moves).
                            continue  # Lifting self-pins / gives opponent 4-in-a-row -> skip
                if revealed:
                    # Restore the uncovered piece's size bit in ``cs0/cs1/cs2``.
                    if revealed_size == 0:
                        cs0 |= source_bit
                    elif revealed_size == 1:
                        cs1 |= source_bit
                    else:
                        cs2 |= source_bit

            # Recurse into child node with player/opponent perspectives swapped
            # (``child_theirs`` becomes child's ``mine``, ``other_stock`` becomes
            # child's ``stock``) and negated alpha-beta window ``(-beta, -alpha)``.
            score = -self.quiescence(
                child_code, child_theirs, child_mine, (cs0, cs1, cs2),
                other_stock, remaining, opp, ply + 1, -beta, -alpha, q_depth - 1
            )
            if score >= beta:
                # Fail-hard beta cutoff: opponent will avoid this branch.
                return beta
            if score > alpha:
                # New best capture score found; tighten lower bound ``alpha``.
                alpha = score

        # Return best score found (at least ``stand_pat`` if it raised ``alpha``).
        return alpha

    def search(self, code, mine, theirs, sizes, stock, other_stock, player, ply, depth, alpha, beta, ext_left=2):
        """Search the game tree using Negamax PVS, Transposition Table, Safe LMR, and Extensions.

        This is the core recursive search function. Key techniques implemented:
        1. **Alpha-Beta Pruning:** Eliminates subtrees that cannot alter the root
           decision because ``alpha >= beta`` proves one side already has a better
           guaranteed alternative elsewhere in the tree.
        2. **Transposition Table (TT):** Caches results keyed by board+reserves+player
           (excluding ``ply``) so identical states reached via different move
           orders reuse prior work and best-move hints.
        3. **Principal Variation Search (PVS):** Searches the first (most likely
           best) move with the full ``[alpha, beta]`` window, then tests later
           moves with a cheap zero-width "null window" ``[alpha, alpha + 1]``
           (negated as ``[-alpha - 1, -alpha]``) to quickly prove they fail low
           (``<= alpha``). Only if a later move unexpectedly beats ``alpha`` inside
           ``(alpha, beta)`` does PVS re-search it with the full window.
        4. **Safe Late Move Reductions (LMR):** Assumes moves sorted late by
           move ordering are unlikely to be best, searching quiet late moves at
           a reduced depth (``depth - 1`` or ``depth - 2``) first, and re-searching
           at full depth if the reduced probe beats ``alpha``.
        5. **Horizon Threat Extension:** Extends by +1 ply near the leaves
           (``depth == 1``) when the player must defend an immediate opponent win,
           capped by ``ext_left`` to prevent infinite check-like extensions.

        Parameters:
            code (int): 96-bit packed board state.
            mine (int): 16-bit mask of squares topped by ``player``.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece size masks.
            stock (int): 6-bit packed reserves of ``player``.
            other_stock (int): 6-bit packed reserves of opponent.
            player (int): Side to move at this node (1 or 2).
            ply (int): Current ply count from start of game.
            depth (int): Remaining full-width search plies from this node.
            alpha (int | float): Lower bound (best score ``player`` can guarantee).
            beta (int | float): Upper bound (opponent's guaranteed upper cap).
            ext_left (int): Remaining horizon threat extensions allowed on this
                branch (starts at 2).

        Returns:
            tuple[int | float, tuple[int, int, int] | None]: ``(best_val, best_move)``
                giving the fail-soft minimax score from ``player``'s perspective
                and the best move tuple ``(src, dest, size)`` (or ``None`` at
                terminal/leaf nodes).

        Raises:
            SearchTimeout: When the per-step wall-clock deadline expires.
        """
        # Increment node counter and check deadline every 64 nodes.
        self.nodes += 1
        if (self.nodes & 63) == 0 and perf_counter() >= self.deadline:
            raise SearchTimeout

        # Base cases: terminal winning lines and game ply cap.
        # Note: subtracting ``ply`` makes shorter wins strictly more valuable
        # than longer wins, and longer losses less negative than immediate ones.
        mate = MATE_SCORE - ply
        if self.active_wins[mine]:
            return mate, None
        if self.active_wins[theirs]:
            return -mate, None
        if ply >= constants.MAX_PLIES:
            return 0, None

        # **Transposition Table Lookup:**
        # The key omits ``ply`` and ``ext_left`` so transpositions across depths
        # share entries. (Tradeoff: a cached value does not reflect proximity to
        # the 100-ply draw cap or remaining extension budget.)
        # TT probe (ply omitted from key so transpositions share subtrees across depths)
        key = (code, stock, other_stock, player)
        entry = self.table.get(key)
        preferred = None
        if entry:
            entry_depth, entry_value, bound, preferred = entry
            # Un-normalize mate scores from distance-to-mate back to absolute
            # ``MATE_SCORE - terminal_ply`` relative to the current ``ply``.
            # Un-normalize mate distance relative to current node's ply
            if abs(entry_value) > MATE_SCORE - constants.MAX_PLIES:
                entry_value = (entry_value - ply) if entry_value > 0 else (entry_value + ply)
            # Reuse the cached score only if it was searched at least as deeply
            # as the current ``depth`` requirement and its bound proves a cutoff.
            if entry_depth >= depth:
                if bound == EXACT:
                    return entry_value, preferred
                if bound == LOWER and entry_value >= beta:
                    return entry_value, preferred
                if bound == UPPER and entry_value <= alpha:
                    return entry_value, preferred

        # **O(1) Immediate Win Shortcut:**
        # Before paying the cost of move generation or dropping into quiescence,
        # check whether ``player`` already has a legal mate-in-1 move. If so,
        # return ``mate - 1`` (mate at ``ply + 1``) immediately.
        # O(1) immediate winning-move shortcut before generation or depth-0 drop
        win = self.winning_move(code, mine, theirs, sizes, stock, player)
        if win is not None:
            return mate - 1, win

        # **Leaf Horizon (depth == 0):**
        # Drop into quiescence search to resolve pending captures, then store
        # the resulting score and bound in the transposition table at depth 0.
        if depth == 0:
            val = self.quiescence(code, mine, theirs, sizes, stock, other_stock, player, ply, alpha, beta)
            bound = UPPER if val <= alpha else (LOWER if val >= beta else EXACT)
            norm_val = val
            # Normalize mate scores to distance-from-current-node before caching.
            if abs(val) > MATE_SCORE - constants.MAX_PLIES:
                norm_val = (val + ply) if val > 0 else (val - ply)
            # Note on TT replacement condition: ``if not entry or ...`` short-
            # circuits to True whenever ``key`` is not yet in ``self.table``, so
            # ``len(self.table) < TABLE_LIMIT`` is never actually enforced on
            # brand-new insertions (same quirk appears on line 782).
            if not entry or entry[0] <= 0:
                if entry or len(self.table) < TABLE_LIMIT:
                    self.table[key] = (0, norm_val, bound, None)
            return val, None

        # Preserve ``initial_alpha`` so at the end of the node we know whether any
        # move actually improved alpha (EXACT) or all moves failed low (UPPER).
        initial_alpha = alpha
        best_val = -inf
        best_move = None
        opp = 3 - player
        s0, s1, s2 = sizes
        bits = self.bits
        top = self.top
        active_wins = self.active_wins
        active_near = self.active_near
        killers = self.killer_moves.get(ply, (None, None))
        history_map = self.history[player]
        searched_any = False
        move_count = 0

        # **Horizon Threat Extension:**
        # Check if the opponent currently has an immediate winning move. If we
        # are at ``depth == 1`` (normally about to drop into capture-only
        # quiescence, which cannot see quiet placements!), extend by +1 ply
        # (keeping ``next_depth = 1`` instead of 0) so we verify whether our
        # defensive move actually neutralizes the opponent's threat.
        # Horizon Threat Extension: extend +1 ply at depth 1 when defending an immediate win
        opponent_threat = self.winning_move(code, theirs, mine, sizes, other_stock, opp)
        in_threat = opponent_threat is not None
        if in_threat and depth == 1 and ext_left > 0:
            next_depth = 1
            child_ext = ext_left - 1
        else:
            next_depth = depth - 1
            child_ext = ext_left

        # **Stage 1: Try the TT Preferred Move First**
        # Searching the best move from a shallower iteration (or transposition)
        # *before* calling ``generate_ordered()`` avoids generating and sorting
        # 20-40 moves altogether whenever this single move causes a beta cutoff.
        # Stage 1: Test TT preferred move before generating/sorting moves
        if preferred is not None:
            src, dest, size = preferred
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
            if size == 0:
                cs0 |= dest_bit
            elif size == 1:
                cs1 |= dest_bit
            else:
                cs2 |= dest_bit

            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            child_theirs = theirs & not_dest
            remaining = stock
            illegal_expose = False

            if src < 0:
                # Reserve drop: subtract 1 from the 2-bit count for ``size``.
                remaining -= 1 << (2 * size)
            else:
                # Board move: lift piece from ``src`` and inspect what lies below.
                source_bit = bits[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0:
                    cs0 ^= source_bit
                elif size == 1:
                    cs1 ^= source_bit
                else:
                    cs2 ^= source_bit
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = top[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            # Uncovering an opponent line is still a legal move
                            # in Goblet Gobblers, but loses immediately at ply+1.
                            illegal_expose = True  # Exposes opponent win -> loses immediately
                            val = -mate + 1
                if revealed:
                    if revealed_size == 0:
                        cs0 |= source_bit
                    elif revealed_size == 1:
                        cs1 |= source_bit
                    else:
                        cs2 |= source_bit

            if not illegal_expose:
                # First move at the node always receives the full [alpha, beta]
                # window (negated to [-beta, -alpha] for the opponent).
                val, _ = self.search(
                    child_code, child_theirs, child_mine, (cs0, cs1, cs2),
                    other_stock, remaining, opp, ply + 1, next_depth, -beta, -alpha, child_ext
                )
                val = -val

            searched_any = True
            move_count = 1
            best_val = val
            best_move = preferred
            if val > alpha:
                alpha = val
            if alpha >= beta:
                # Immediate beta cutoff on the TT move: reward it in the history
                # table, store a LOWER bound in TT, and return without generating
                # any other moves!
                history_map[preferred] = history_map.get(preferred, 0) + depth * depth
                norm_best = best_val
                if abs(best_val) > MATE_SCORE - constants.MAX_PLIES:
                    norm_best = (best_val + ply) if best_val > 0 else (best_val - ply)
                # Note: ``not entry`` short-circuits before ``len(self.table) < TABLE_LIMIT``
                # (same TT-cap quirk as lines 542 and 782).
                if not entry or depth >= entry[0] or len(self.table) < TABLE_LIMIT:
                    self.table[key] = (depth, norm_best, LOWER, best_move)
                return best_val, best_move

        # **Stage 2: Generate and Order All Remaining Moves**
        # Stage 2: Order remaining moves
        ordered_moves = self.generate_ordered(
            mine, theirs, sizes, stock, opponent_threat,
            killers[0], killers[1], history_map, exclude=preferred
        )

        # Handle the case where ``player`` has zero legal moves (neither a TT
        # move nor any generated move).
        if not ordered_moves and not searched_any:
            # Under ``ALLOW_MOVES=True``, having no legal moves loses immediately;
            # under ``ALLOW_MOVES=False``, if neither side can place, it's a draw,
            # otherwise the current player passes the turn (``must_pass``).
            # With ALLOW_MOVES=True, having zero moves loses; otherwise check pass/stalemate
            if self.allow_moves:
                return -mate, None
            if not self.generate_raw(theirs, sizes, other_stock):
                return 0, None
            val, _ = self.search(code, theirs, mine, sizes, other_stock, stock,
                                 opp, ply + 1, next_depth, -beta, -alpha, child_ext)
            return -val, None

        k0, k1 = killers
        # A node is a **Principal Variation (PV) node** when its window is wider
        # than 1 integer unit (``beta - alpha > 1``), as opposed to a zero-width
        # null-window probe where ``beta == alpha + 1``.
        is_pv = (beta - alpha) > 1
        # Protect more early siblings inside exact PV nodes (first 8 moves) than
        # inside zero-window cut/all nodes (first 5 moves) before applying LMR.
        lmr_min_idx = 8 if is_pv else 5  # Protect more siblings inside exact PV windows
        # Remember whether ``player`` already had a 1-away threat before moving,
        # so LMR can detect and protect moves that *newly create* a threat.
        had_near_before = bool(active_near[mine])

        # Iterate through all remaining ordered moves.
        for move in ordered_moves:
            # Apply move bits and reject moves that uncover an opponent 4-in-a-row
            src, dest, size = move
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            # True if this move covers an opponent piece on ``dest``.
            is_gobble = bool(dest_bit & theirs)

            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
            if size == 0:
                cs0 |= dest_bit
            elif size == 1:
                cs1 |= dest_bit
            else:
                cs2 |= dest_bit

            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            child_theirs = theirs & not_dest
            remaining = stock
            illegal_expose = False

            if src < 0:
                remaining -= 1 << (2 * size)
            else:
                source_bit = bits[src]
                child_code ^= player << (6 * src + 2 * size)
                if size == 0:
                    cs0 ^= source_bit
                elif size == 1:
                    cs1 ^= source_bit
                else:
                    cs2 ^= source_bit
                old_stack = (child_code >> (6 * src)) & 63
                revealed, revealed_size, _ = top[old_stack]
                if revealed != player:
                    child_mine ^= source_bit
                    if revealed:
                        child_theirs |= source_bit
                        if active_wins[child_theirs]:
                            # Move uncovers an opponent winning line -> immediate loss.
                            illegal_expose = True
                            val = -mate + 1
                if revealed:
                    if revealed_size == 0:
                        cs0 |= source_bit
                    elif revealed_size == 1:
                        cs1 |= source_bit
                    else:
                        cs2 |= source_bit

            if not illegal_expose:
                child_sizes = (cs0, cs1, cs2)
                if not searched_any:
                    # If no TT move was searched in Stage 1, this is the first
                    # move of the node and gets the full ``[alpha, beta]`` window.
                    # First searched move receives full [alpha, beta] window
                    val, _ = self.search(
                        child_code, child_theirs, child_mine, child_sizes,
                        other_stock, remaining, opp, ply + 1, next_depth, -beta, -alpha, child_ext
                    )
                    val = -val
                else:
                    # **Safe Late Move Reductions (LMR):**
                    # Late quiet moves far down the ordered list are likely
                    # inferior to the first move. Searching them at a reduced
                    # depth (1 or 2 plies shallower) with a null window saves
                    # huge amounts of tree size. LMR is disabled ("safe") when:
                    # - depth < 3 (too close to leaves)
                    # - move_count < lmr_min_idx (early promising moves)
                    # - in_threat is True (defending an immediate mate-in-1)
                    # - is_gobble is True (tactical capture)
                    # - move is a killer move (k0 or k1)
                    # - move creates a brand-new 1-away threat (not had_near_before
                    #   and active_near[child_mine] is non-empty)
                    # Safe LMR: only reduce late quiet moves that don't defend/gobble/create threats
                    do_lmr = (
                        depth >= 3
                        and move_count >= lmr_min_idx
                        and not in_threat
                        and not is_gobble
                        and move != k0
                        and move != k1
                        and (had_near_before or not active_near[child_mine])
                    )
                    if do_lmr:
                        # Reduce by 2 plies for very late moves at depth >= 5,
                        # otherwise by 1 ply; clamp to at least depth 1 so the
                        # probe still searches at least one full ply before quiescence.
                        red = 2 if (depth >= 5 and move_count >= 14) else 1
                        red_depth = next_depth - red
                        if red_depth < 1:
                            red_depth = 1
                        # Reduced null-window probe: (-alpha - 1, -alpha) tests
                        # whether this move can even reach alpha + 1.
                        # Reduced null-window probe; re-search full depth if it beats alpha
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, red_depth, -alpha - 1, -alpha, child_ext
                        )
                        val = -val
                        if val > alpha:
                            # The reduced search unexpectedly beat alpha! Re-search
                            # at full ``next_depth`` (still null-window first) to
                            # verify whether the improvement holds at full depth.
                            val, _ = self.search(
                                child_code, child_theirs, child_mine, child_sizes,
                                other_stock, remaining, opp, ply + 1, next_depth, -alpha - 1, -alpha, child_ext
                            )
                            val = -val
                    else:
                        # **PVS Zero-Window (Null-Window) Probe:**
                        # Test whether this sibling move is <= alpha. Because the
                        # window width is 1 (``alpha`` to ``alpha + 1``), most
                        # inferior moves prune rapidly.
                        # Standard PVS zero-window probe
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, next_depth, -alpha - 1, -alpha, child_ext
                        )
                        val = -val

                    # **PVS Full-Window Re-Search:**
                    # If the null-window probe proved ``val > alpha`` AND ``val < beta``
                    # (meaning we are in an open PV window and the first move
                    # was NOT actually best), the exact score is unknown, so we
                    # must re-search with the full ``(-beta, -alpha)`` window.
                    # (If ``val >= beta``, fail-soft already proved a beta cutoff
                    # so no full-window re-search is needed.)
                    # PVS full-window re-search on fail-high inside (alpha, beta)
                    if alpha < val < beta:
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, next_depth, -beta, -alpha, child_ext
                        )
                        val = -val

            searched_any = True
            move_count += 1
            # Update best move and best score seen so far at this node.
            if val > best_val:
                best_val = val
                best_move = move
            if val > alpha:
                alpha = val
            if alpha >= beta:
                # **Beta Cutoff (Fail-High):**
                # This move is at least as good as ``beta``, so the opponent
                # will never allow the game to reach this position. Stop
                # searching remaining sibling moves and record this move in
                # the dual killer slots and history table.
                # Record killer slot and quadratic depth history bonus on beta cutoff
                if move != k0:
                    # Shift old primary killer ``k0`` into secondary slot ``k1``.
                    self.killer_moves[ply] = (move, k0)
                # Quadratic depth bonus (depth^2) prioritizes cutoffs higher in
                # the tree, which prune exponentially larger subtrees.
                history_map[move] = history_map.get(move, 0) + depth * depth
                break

        # Classify the node's final TT bound relative to ``initial_alpha`` and ``beta``.
        bound = UPPER if best_val <= initial_alpha else (LOWER if best_val >= beta else EXACT)
        norm_best = best_val
        # Normalize mate scores to distance-from-this-node before storing in TT.
        if abs(best_val) > MATE_SCORE - constants.MAX_PLIES:
            norm_best = (best_val + ply) if best_val > 0 else (best_val - ply)

        # Store result in the transposition table.
        # Note (subtle quirk preserved from original): because ``not entry``
        # evaluates to True whenever ``key`` is absent from ``self.table``,
        # ``len(self.table) < TABLE_LIMIT`` is bypassed on new insertions, so
        # ``self.table`` can grow beyond ``TABLE_LIMIT`` entries over a game.
        # Depth-preferred TT replacement preserves deeper nodes when table fills
        if not entry or depth >= entry[0] or len(self.table) < TABLE_LIMIT:
            self.table[key] = (depth, norm_best, bound, best_move)

        return best_val, best_move

    # ------------------------------------------------------------------
    # Step Interface
    # ------------------------------------------------------------------
    def step(self, board, reserves, player, opponent):
        """Select the best move for ``player`` using iterative-deepening PVS.

        This is the public entry point called by the game simulator on each of
        the agent's turns.

        Parameters:
            board (np.ndarray): Fresh copy of the (4, 4, 3) int8 board array.
            reserves (np.ndarray): Fresh copy of the (3, 3) int8 reserve counts.
            player (int): This agent's player number (1 or 2).
            opponent (int): The opponent's player number (2 or 1).

        Returns:
            Move | None: The chosen ``helpers.Move`` object, or ``None`` if no
                legal moves exist (e.g., when ``ALLOW_MOVES=False`` requires passing).
        """
        # Set the hard internal deadline to 1.78s (or 0.22s before
        # ``constants.STEP_TIME_LIMIT`` if lowered), preventing timeout strikes.
        self.deadline = perf_counter() + min(TIME_BUDGET, constants.STEP_TIME_LIMIT - 0.22)
        self.nodes = 0
        self.completed_depth = 0
        # Clear killer moves between turns because ply indices shift by 2.
        self.killer_moves.clear()

        # **History Aging:**
        # Halve all history heuristic scores (right-shift by 1) at the start of
        # each turn and delete entries that decay to 0. This keeps older
        # opening move preferences from dominating midgame/endgame ordering.
        # Halve history scores each turn so stale opening preferences fade
        hmap = self.history[player]
        for k in list(hmap):
            v = hmap[k] >> 1
            if v:
                hmap[k] = v
            else:
                del hmap[k]

        # Compute current game ply (0-indexed):
        # Player 1 plays plies 0, 2, 4, ...; Player 2 plays plies 1, 3, 5, ...
        ply = 2 * self.turn_count + player - 1
        self.turn_count += 1

        # Encode NumPy state into 96-bit board + 16-bit planar bitmasks.
        code, self.obstacle, mine, theirs, sizes, stocks = self.encode(board, reserves, player)
        # Bitmask of all non-obstacle squares on the 4x4 board.
        self.open_squares = self.full ^ self.obstacle
        # Snapshot active game rules onto ``self`` for fast attribute lookup.
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        # Pre-filter winning lines to exclude any line passing through the obstacle.
        # Keep only winning lines unobstructed by this game's obstacle
        self.active_lines = tuple(line for line in self.lines[self.win_length] if not (line & self.obstacle))
        self.active_wins = self.wins[self.win_length]
        self.active_near = self.near[self.win_length]

        # **Immediate Root Win Check:**
        # If an immediate 1-move win is available right now, play it at once
        # without spending time on iterative deepening.
        # Immediate root win check
        win = self.winning_move(code, mine, theirs, sizes, stocks[0], player)
        if win is not None:
            src, dest, size = win
            return Move(None if src < 0 else self.cells[src], self.cells[dest], size)

        # Verify at least one move exists and pick ``moves[0]`` as an emergency
        # fallback in case depth 1 is somehow interrupted by a timeout.
        moves = self.generate_raw(mine, sizes, stocks[0])
        if not moves:
            return None

        best_move = moves[0]  # Safe fallback if depth 1 ever times out

        # **Iterative Deepening Loop:**
        # Repeatedly search from depth 1 up to the remaining game ply horizon
        # (``constants.MAX_PLIES - ply``). Each completed iteration populates the
        # transposition table and history table, making the *next* deeper
        # iteration much faster due to improved move ordering.
        # Iterative deepening up to game ply horizon
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                score, move = self.search(
                    code, mine, theirs, sizes, *stocks,
                    player, ply, depth, -inf, inf
                )
            except SearchTimeout:
                # Time budget expired mid-iteration; discard the partial result
                # and keep ``best_move`` from the last fully completed depth.
                break  # Keep best_move from the last fully completed iteration

            if move is not None:
                best_move = move
                self.completed_depth = depth

            # Stop searching deeper once a forced win or forced loss within the
            # search horizon has been mathematically proven.
            if abs(score) >= MATE_SCORE - constants.MAX_PLIES:
                break  # Stop early once a forced win/loss is proven

        # Convert internal ``(src, dest, size)`` representation back to a
        # ``helpers.Move`` object using ``(row, col)`` tuples from ``self.cells``.
        src, dest, size = best_move
        return Move(None if src < 0 else self.cells[src], self.cells[dest], size)
