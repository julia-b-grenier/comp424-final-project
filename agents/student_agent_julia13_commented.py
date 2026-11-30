"""
===============================================================================
HIGH-LEVEL ARCHITECTURE & OVERVIEW
===============================================================================

Note on terminology: Throughout this file, **"mate"** (e.g., ``MATE_SCORE`` or
"mate-in-1") is borrowed from chess-engine terminology and refers to a **proven
forced win** (positive score) or **proven forced loss** (negative score) within
the search horizon.

Note on terminology: **Quiescence** literally means "being quiet or settled."
In game search, a position is "quiet" when no immediate back-and-forth
gobbling captures are happening. Stopping to score a board with ``evaluate()``
right in the middle of a gobbling exchange can be misleading—like judging who
is winning a chess trade after only one side has captured. **Quiescence search**
keeps exploring only opponent-gobbling moves (up to 2 extra plies) until the
board settles into a quiet position before scoring it.

1. General Decision-Making Strategy
-----------------------------------
The agent acts as a rational adversarial searcher: it assumes both players
always select the best available move. Because the full game tree cannot be
explored exhaustively within the 2.0-second per-move limit
(``STEP_TIME_LIMIT``), the agent combines:
- **Iterative Deepening** under a 1.78-second time budget (leaving ~220 ms of
  headroom below the 2.0-second limit to avoid timeout strikes).
- **Negamax Alpha-Beta Search** with **Principal Variation Search (PVS)** to
  prune branches that cannot influence the root decision.
- **Static Heuristic Evaluation** at quiet leaves to estimate who stands
  better when neither side has a forced win within the search horizon.

2. Search Architecture & Key Upgrades in ``julia13``
----------------------------------------------------
The search engine consists of three cooperating layers:
- **Iterative Deepening Driver (``step``):** Runs full-width searches at depths
  1, 2, 3, ..., retaining the best move only from fully completed iterations.
  Additional steps are done and serve as between-turn maintenance to keep the agent's
  persistent search memory fast and relevant. So before each turn's search, ``step`` 
  also performs **Bounded Between-Turn TT Pruning**. This means that if the table is full
  (``len(self.table)`` exceeds ``TABLE_LIMIT``), then the shallow entries(entries with
  ``depth <= 1``) are removed since those are cheaper to recompute. Also, during this
  maintenance phase, the old history scores are halved to ensure that a move that
  dominated the opening will not accumulate a huge score that no longer makes sense in
  the midgame or endgame.

- **Main Tree Search (``search``):** Implements **Negamax PVS** with:
  - *Transposition Table (TT)* caching previously analyzed positions across
    depths and turns. In game-playing, "transposition" means reaching the exact 
    same game state via two or more different sequences of moves. Both sequence
    produce the exact same board, reserves and player-to-move. Without caching, 
    a standard tree search treats these as two separate branches and re-explores 
    the entire subtree below that position twice. A Transposition Table (TT) 
    collapses those duplicate branches in the search tree into a single shared node.
    In addition, it using strict depth-preferred replacement, meaning that if the
    entry is already in the table, it is only overwritten if the new search is at
    least as deep as the cached one. This helps preserving the much more valuable
    deep subtree.
  - *O(1) Immediate Win Shortcut* (``winning_move``) to detect mate-in-1 before
    generating moves. 
  - *Staged Move Generation*: tests the cached TT best move first before
    paying the cost of generating and sorting the remaining moves. Here, "tests"
    means that we recursively search that move first to see if it already causes
    a beta cutoff. If there is a beta cutoff(TT best move scores >= beta), then
    it returns immediately and avoid generating, scoring and sorting the other
    20~40 legal moves at that node.
  - *Horizon Threat Extension*: at depth == 1 when facing an immediate opponent win,
    verify whether a desperate defense at the edge of the search actually works,
    instead of just pushing the loss 1 move past the horizon. It does that by 
    extending the search by +1 ply to determined if we genuinely neutralized 
    the danger.
  - *Safe Late Move Reductions (LMR)*: is a search optimization that searches
    unpromising moves late in the move list at a shallower depth (1 or 2 plies 
    shallower) to save time. However, if a move unexpectedly looks good, it 
    re-searching at full depth the node. It is "Safe" LMR because it disables
    reduction(searching at reduce depth) whenever a move has tactical potential.
  - **Exact Near-Line Count Guard**: is also perform alongside Safe LMR. In
    addition to checking a boolean flag for whether the player already had
    a threat, ``julia13`` counts ``len(active_near[mine])`` before and after
    the move so quiet moves that build a second simultaneous 1-away threat
    (a fork) are never mistakenly searched at reduced depth when it's actually 
    tactically important.
  - *Dual Killer Moves* and *History Heuristic* to improve move ordering.
  
- **Quiescence Search (``quiescence``):** At ``depth == 0``, resolves volatile
  opponent-gobbling captures up to ``q_depth=2`` extra plies so temporary
  gobbles are settled before static evaluation.

4. Evaluation Approach (``evaluate``)
-------------------------------------
At quiet leaves, ``evaluate`` computes an **antisymmetric** integer score
(``eval(state, P2) == -eval(state, P1)``) based on:
- Reserve material plus higher-valued active on-board top pieces.
- Unobstructed line potential weighted by pieces held and attenuated by
  opponent blockers, skipping lines that are combinatorially unblockable given
  the player's Medium/Large gobbler supply.
- Large-piece anchors on live lines (immune to gobbling).
- Single-gap winning threats (checking whether a large enough attacker exists),
  multi-threat forks, and pinning traps.
- **2-Generation Rotating Eval Cache:** Instead of freezing once a single
  cache hits capacity, ``julia13`` rotates ``eval_cache`` into
  ``prev_eval_cache`` at ``EVAL_CACHE_LIMIT`` (196,608 entries) and promotes
  reused entries from ``prev_eval_cache`` back into ``eval_cache``, keeping
  midgame and endgame hit rates high.

5. Principal Optimization Techniques
------------------------------------
- **Bitboard Representation (``encode``):** Packs the 4x4x3 board into one
  96-bit integer (6 bits per cell: 2 bits each for S, M, L), paired with
  16-bit planar top-piece masks (``mine``, ``theirs``, ``s0``, ``s1``, ``s2``,
  ``obstacle``) and 6-bit packed reserves.
- **Precomputed Lookup Tables (``__init__``):** Builds ``self.top`` (64-entry
  stack decoder) and ``self.wins`` / ``self.near`` (65,536-entry tables across
  all 2^16 occupancy masks) for O(1) win and 1-away threat detection.
- **Move Ordering, PVS & Safe LMR:** Maximizes alpha-beta cutoffs via staged
  TT ordering, threat blocking, MVV-style capture scoring, killers, history,
  zero-window probes, and guarded depth reductions.

6. Component Interaction & Numbered Execution Flow
--------------------------------------------------
1. ``__init__`` runs once per game: precomputes bitmasks, centrality scores,
   ``self.top``, ``self.wins``, and ``self.near``, and initializes persistent
   caches (``table``, ``eval_cache``, ``prev_eval_cache``, ``history``).
2. On each turn, ``step(board, reserves, player, opponent)`` sets a 1.78s
   deadline, clears per-search ``killer_moves``, trims shallow TT entries if
   ``len(self.table) > TABLE_LIMIT``, and halves ``history[player]`` scores.
3. ``step`` calls ``encode`` to build the bitboards and snapshots active game
   rules (``ALLOW_MOVES``, ``WIN_LENGTH``) and obstacle-free ``active_lines``.
4. ``step`` runs ``winning_move`` for an instant O(1) root win; if found, it
   immediately returns that ``Move``.
5. Otherwise, ``step`` calls ``generate_raw`` to confirm legal moves exist and
   establish a fallback ``best_move = moves[0]``.
6. ``step`` runs iterative deepening (``depth = 1, 2, ...``), calling
   ``search`` with ``(-inf, +inf)``.
7. Inside ``search``, the engine checks timeout, terminal wins/ply-cap, the TT,
   and immediate wins; at ``depth == 0`` it delegates to ``quiescence`` (which
   calls ``generate_captures`` and ``evaluate``); at ``depth >= 1`` it tests
   the TT move first and then iterates over ``generate_ordered`` moves with
   PVS and fork-safe LMR.
8. When iterative deepening finishes, proves a forced win/loss, or catches
   ``SearchTimeout``, ``step`` converts the winning ``(src, dest, size)``
   tuple from the last completed iteration into a ``helpers.Move`` and returns it.
"""

# ``inf`` provides positive infinity (and ``-inf`` negative infinity) for
# initializing unbounded alpha-beta windows ``(-inf, inf)`` at the search root
# and worst-case initial scores ``best_val = -inf`` inside ``search()``.
from math import inf

# ``perf_counter`` provides a timer and is used to abort 
# search cleanly before hitting the 2.0-second turn limit.
from time import perf_counter

# ``constants`` stores board geometry (``BOARD_SIZE``), cell markers
# (``OBSTACLE``), live game rule flags (``ALLOW_MOVES``, ``WIN_LENGTH``), and
# tournament limits (``MAX_PLIES``, ``STEP_TIME_LIMIT``). Importing the module
# allows ``step()`` to read the live rule flags set by ``configure_rules()``.
import constants

# ``Agent`` is the base class
from agents.agent import Agent

# ``LINES`` maps win length (3 or 4) to tuples of winning cell coordinates, and
# ``Move`` is the immutable dataclass returned by ``step()``.
from helpers import LINES, Move

# ``register_agent`` registers this class in ``store.AGENT_REGISTRY``.
from store import register_agent

# ``MATE_SCORE`` is the base score assigned to forced wins (+MATE_SCORE) and
# forced losses (-MATE_SCORE). It dominates any heuristic ``evaluate()`` score.
# Subtracting ``ply`` ensures faster forced wins rank higher than slower wins,
# and slower forced losses rank higher (less negative) than immediate ones.
MATE_SCORE = 10_000_000

# ``TABLE_LIMIT`` (3 * 2^17 = 393,216) is a **soft cap** checked between turns
# in ``step()`` rather than inside ``search()``. When ``len(self.table)``
# exceeds this threshold after a turn, shallow entries (depth 0, then depth 1)
# are pruned to keep memory well below the 500 MB per-agent limit while
# preserving valuable deep interior nodes.
TABLE_LIMIT = 393_216

# ``EVAL_CACHE_LIMIT`` (3 * 2^16 = 196,608) is the capacity of a single
# generation in the 2-generation rotating evaluation cache. Because at most two
# generations (``eval_cache`` and ``prev_eval_cache``) exist concurrently, total
# live cached evaluations are bounded at <= 2 * 196,608 = 393,216 entries.
# Two caches are used to avoid being blocked when the cache is fulled. Indeed,
# when eval_cache reaches EVAL_CACHE_LIMIT, the old prev_eval_cache is discaraded
# and the full eval_cache shifts into prev_eval_cache and a fresh empty {} becomes
# the new eval_cache
EVAL_CACHE_LIMIT = 196_608

# Transposition Table (TT) bound flags:
# - EXACT (0): Node's minimax value fell strictly inside (alpha, beta), so the
#   stored score is exact for the recorded depth.
# - LOWER (1): A beta cutoff (fail-high, score >= beta) occurred; the true value
#   is at least ``entry_value``.
# - UPPER (2): No move improved alpha (fail-low, score <= initial_alpha); the
#   true value is at most ``entry_value``.
EXACT, LOWER, UPPER = 0, 1, 2

# ``TIME_BUDGET`` sets the internal search duration cap (1.78s), leaving a
# ~220 ms safety buffer below ``constants.STEP_TIME_LIMIT`` (2.0s) so the agent
# never incurs a soft-timeout strike due to timer granularity or unwinding.
TIME_BUDGET = 1.78

# HB_WEIGHTS_4 is a 5×5 lookup table that scores how valuable a single 
# 4-square line (row, column, or diagonal) is to us, based on two numbers:
# - Row (held_count, 0..4): how many of the 4 squares we control on top.
# - Column (blocker_count, 0..4): how many of the 4 squares the opponent 
#       controls on top ("blockers").
# - (Any remaining squares on that line are empty.)
HB_WEIGHTS_4 = (
    (0, 0, 0, 0, 0),
    (500, 192, 74, 28, 0),
    (2000, 770, 296, 0, 0),
    (6800, 2618, 0, 0, 0),
    (0, 0, 0, 0, 0),
)

# Fallback line scoring tables when ``WIN_LENGTH == 3``(There is an obstacle):
# - ``LINE_WEIGHTS_3[held_count]`` gives base value for holding 1 or 2 squares.
# - ``BLOCKER_FACTOR_3[blocker_count]`` stores fixed-point decay multipliers
#   scaled by 1000 for fast integer division ``// 1000``.
#   (Indices 3 and 4 are unused because a 3-cell line with >= 1 held piece can
#   have at most 2 opponent blockers.)W
LINE_WEIGHTS_3 = (0, 600, 4200, 0)
BLOCKER_FACTOR_3 = (1000, 385, 148, 57, 22)


class SearchTimeout(Exception):
    """Lightweight exception raised when the per-turn time budget expires.

    Raising an exception immediately unwinds arbitrary levels of recursive
    calls in ``search()`` and ``quiescence()`` back to ``step()``, avoiding the
    overhead of checking and propagating a timeout flag after every recursive
    call.
    """

    pass

@register_agent("student_agent_julia13")
class StudentAgent(Agent):
    """
    Game-playing agent using an optimized alpha-beta search (PVS) over a bit-encoded board.
    Combines Principal Variation Search (PVS), a 2-generation evaluation cache,
    a bounded transposition table, and fork-safe Late Move Reductions (LMR).

    Maintains:
    - Precomputed board geometry (self.cells, self.bits, self.full,
      self.centrality, self.lines)
    - 6-bit cell-stack lookup table (self.top)
    - 16-bit win and 1-away threat tables (self.wins, self.near)
    - Persistent search tables (self.table, self.eval_cache,
      self.prev_eval_cache, self.history, self.killer_moves)
    - Recursive search, quiescence, and evaluation methods (search,
      quiescence, evaluate)
    """

    def __init__(self):
        """Initialize agent metadata, persistent caches, and O(1) bitboard tables.

        Runs once per game within ``constants.INIT_TIME_LIMIT`` (30s). Precomputes
        4x4 cell mappings, centrality scores, winning-line bitmasks, the 64-entry
        ``self.top`` stack decoder, and 65,536-entry ``wins`` and ``near`` tables
        for both 3-in-a-row and 4-in-a-row rule variants.
        """
        # Initialize ``Agent`` defaults (e.g., ``self.autoplay = True``).
        super().__init__()
        # Agent display name used in simulator summaries and logs.
        self.name = "StudentAgent"
        # Number of moves this agent has played so far in the current game.
        self.turn_count = 0
        # Deepest iterative-deepening iteration completed on the latest turn.
        self.completed_depth = 0

        # **Transposition Table (TT):**
        # Maps ``(code, stock, other_stock, player)`` ->
        # ``(depth, value, bound, best_move)``. Persists across turns and is
        # pruned between turns in ``step()`` when exceeding ``TABLE_LIMIT``.
        self.table = {}

        # **2-Generation Rotating Evaluation Cache:**
        # ``eval_cache`` stores newly evaluated positions. The cache always
        # stores the key and the score as if Player 1 were looking at the board.
        # This works between score(P2)=-score(P1). This saves memory and let
        # the players share cached evaluations.
        # When ``eval_cache`` hits ``EVAL_CACHE_LIMIT``, it is
        # demoted to ``prev_eval_cache`` and a fresh ``eval_cache`` is created.
        # Hits in ``prev_eval_cache`` are promoted back into ``eval_cache``.
        self.eval_cache = {}
        self.prev_eval_cache = {}

        # **History Heuristic Tables:**
        # One dictionary per player (1 and 2) that tracks how effective each
        # move ``(src, dest, size)`` has been at causing beta cutoffs (with
        # deeper cutoffs earning a bigger bonus). Moves with higher scores are
        # tried earlier in future searches, and old scores are halved each turn
        # so outdated preferences fade out.
        self.history = {1: {}, 2: {}}

        # **Killer Move Table:**
        # Remembers up to 2 moves ``(k0, k1)`` per search depth (``ply``) that
        # recently caused a beta cutoff in another branch. If a move worked well
        # at that same depth elsewhere, trying it early in sibling positions
        # often triggers quick cutoffs too. Cleared every turn since depth
        # numbers shift on the next move.
        self.killer_moves = {}

        # Visited node counter used for periodic timer deadline checks.
        self.nodes = 0

        # Precompute board geometry and lookup tables for O(1) operations during search.

        # Maps a 1D square index (0..15) back to its (row, col) coordinate,
        # used when converting internal move indices into a ``Move`` in ``step()``.
        self.cells = tuple(
            # iterates over the generator, consumes all 16 (r, c) pairs it yields
            # packs them into a 16-element tuple: ((0, 0), (0, 1), ..., (3, 3))
            (r, c)
            for r in range(constants.BOARD_SIZE)
            for c in range(constants.BOARD_SIZE)
        )
        # Precomputed 1-hot bitmasks (1 << i) so hot search loops can test,
        # set, or clear square ``i`` without recomputing bit shifts.
        # 1 << i, shifts the bit 1 by i (e.g., 1 << 2 = 0b100 = 4).
        self.bits = tuple(1 << i for i in range(16))
        # 16-bit mask with all 16 squares set (0xFFFF), used with XOR to compute
        # complements (e.g., ``self.full ^ self.obstacle`` for playable squares).
        self.full = (1 << 16) - 1

        # Manhattan distance to the nearest board edge:
        # corners = 0, side edges = 1, center 2x2 squares = 2.
        # Central squares belong to more winning lines and serve as a tie-breaker.
        self.centrality = tuple(
            min(r, constants.BOARD_SIZE - 1 - r) + min(c, constants.BOARD_SIZE - 1 - c)
            for r, c in self.cells
        )

        # Temporary coordinate-to-index map used to build bitmask lines.
        indexes = {cell: i for i, cell in enumerate(self.cells)}
        # Map win length (3 or 4) -> tuple of 16-bit winning-line masks.
        # Example: {4: (0b1111, ...)} where 0b1111 (15) is the top row(the 4 cells of row 0).
        self.lines = {}
        for length, lines in LINES.items():
            line_masks = []
            for line in lines:
                mask = 0
                for cell in line:
                    mask += self.bits[indexes[cell]]
                line_masks.append(mask)
            self.lines[length] = tuple(line_masks)

        # Precompute a 64-entry lookup table decoding every possible 6-bit cell
        # stack ``low | (mid << 2) | (high << 4)`` into ``(owner, size, below)``.
        top_table = []
        # Iterate over all 64 (2^6) possible combinations of (S, M, L) 2-bit slots.
        for stack in range(64):
            high, mid, low = (stack >> 4) & 3, (stack >> 2) & 3, stack & 3
            if high:
                # Large piece on top; ``stack & 15`` (0b001111) keeps S+M underneath.
                owner, size, below = high, 2, stack & 15
            elif mid:
                # Medium piece on top; ``stack & 3`` (0b000011) keeps S underneath.
                owner, size, below = mid, 1, stack & 3
            elif low:
                # Small piece on top; nothing underneath.
                owner, size, below = low, 0, 0
            else:
                # Empty cell stack (0).
                owner = size = below = 0
            top_table.append((owner, size, below))
        self.top = tuple(top_table)

        # Precompute O(1) win and 1-away threat lookup tables over all 2^16
        # (65,536) possible 16-bit occupancy bitmasks for win lengths 3 and 4
        # (3-in-a-row and 4-in-a-row).
        self.wins = {}
        self.near = {}

        # Outer loop builds independent tables for length 3 and length 4.
        for length, lines in self.lines.items():
            # ``wins[mask]`` = 1 iff ``mask`` contains at least one full line.
            wins = bytearray(self.full + 1)
            # ``near[mask]`` = list of ``(line, gap)`` pairs where ``mask`` has
            # all squares of ``line`` except the single 1-bit square ``gap``.
            near = [[] for _ in wins]

            # Iterate over each winning line for this ``length``.
            for line in lines:
                # ``extras`` holds all board squares outside ``line``.
                extras = self.full ^ line
                rest = extras

                # Enumerate every subset ``rest`` of ``extras`` in descending
                # order using ``rest = (rest - 1) & extras``. Because a player
                # typically holds extra pieces outside the winning line, indexing
                # ``line | rest`` and ``(line ^ gap) | rest`` covers all possible
                # board occupancies in O(1) at search time.
                while True:
                    # The board mask = line | rest = line OR rest = the
                    # cells in the line that the player owns plus the extra
                    # cells outside the line.
                    # This marks the board mask as a winning board 
                    # configuration in the wins lookup table.
                    wins[line | rest] = 1
                    gaps = line
                    # Split ``line`` into each single missing square ``gap``.
                    while gaps:
                        # Isolate lowest set bit of ``gaps`` (two's complement trick)
                        # and clear it via XOR.
                        gap = gaps & -gaps
                        gaps ^= gap
                        # Note: ``gap`` is 0 in ``(line ^ gap) | rest``, so
                        # ``near[mine]`` contains only lines where ``gap`` is not
                        # currently controlled by ``mine``.
                        near[(line ^ gap) | rest].append((line, gap))
                    # Stop after processing the empty subset ``rest == 0`` so
                    # ``(0 - 1) & extras`` does not wrap around.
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

        Parameters:
            board (np.ndarray): Shape (4, 4, 3) int8 array (0=empty, 1=P1, 2=P2,
                3=obstacle). The 3 comes from tracking the stacking of the pieces: 
                board[r,c,0] = small slot, board[r,c,1] = medium slot,
                board[r,c,2] = large slot.
            reserves (np.ndarray): Shape (3, 3) int8 array of remaining reserve
                piece counts per player and size.
            player (int): Root player ID (1 or 2).

        Returns:
            tuple: ``(code, obstacle, mine, theirs, (s0, s1, s2), stocks)`` where:
                - ``code`` (int): 96-bit board encoding (6 bits per cell).
                - ``obstacle`` (int): 16-bit obstacle mask.
                - ``mine`` (int): 16-bit mask of squares topped by ``player``.
                - ``theirs`` (int): 16-bit mask of squares topped by opponent.
                - ``(s0, s1, s2)`` (tuple[int, int, int]): 16-bit planar masks
                  of cells whose *visible top* piece is S, M, or L.
                - ``stocks`` (tuple[int, int]): ``(my_stock, opp_stock)``, each
                  packing ``S | (M << 2) | (L << 4)`` into 6 bits.
        """
        code = obstacle = mine = theirs = s0 = s1 = s2 = 0
        bits = self.bits
        top = self.top

        # Convert NumPy array to nested Python lists once for faster iteration,
        # flattening row-major so ``i`` matches ``self.cells[i]`` / ``self.bits[i]``.
        for i, stack in enumerate(cell for row in board.tolist() for cell in row):
            low, mid, high = stack
            # Pack 3 slots (2 bits each) into a 6-bit integer (0..63).
            packed = low | (mid << 2) | (high << 4)
            code |= packed << (6 * i)
            bit = bits[i]

            # Obstacle cells store ``constants.OBSTACLE`` (3) in all slots;
            # record in ``obstacle`` and skip player/size masks.
            if low == constants.OBSTACLE:
                obstacle |= bit
                continue

            # Decode visible top piece of cell ``i`` via ``self.top``.
            owner, size, _ = top[packed]
            if owner:
                if size == 0:
                    s0 |= bit
                elif size == 1:
                    s1 |= bit
                else:
                    s2 |= bit
                if owner == player:
                    mine |= bit
                else:
                    theirs |= bit

        # Pack (S, M, L) reserve counts into 6 bits each, ordered ``(player, opp)``.
        stocks = tuple(
            sum(int(reserves[p, s]) << (2 * s) for s in range(3))
            for p in (player, 3 - player)
        )
        return code, obstacle, mine, theirs, (s0, s1, s2), stocks

    def winning_move(self, code, mine, theirs, sizes, stock, player):
        """Return an immediate legal winning move for ``player`` if one exists.

        Uses ``self.active_near[mine]`` to inspect only 1-away lines rather than
        scanning every winning line or simulating all moves.

        Parameters:
            code (int): 96-bit packed board state.
            mine (int): 16-bit mask of squares topped by ``player``.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece masks.
            stock (int): 6-bit packed reserves of ``player``.
            player (int): Player ID (1 or 2) to check for a win-in-1.

        Returns:
            tuple[int, int, int] | None: First legal ``(src, dest, size)``
                winning move found (``src == -1`` for reserve placement), or
                ``None`` if no immediate win exists.

        Note:
            Returns only the *first* winning move found; when called for the
            opponent in ``search()``, additional simultaneous threats are not
            enumerated.
        """
        obstacle = self.obstacle
        top = self.top
        allow_moves = self.allow_moves
        active_wins = self.active_wins

        # Inspect every precomputed 1-away line for ``mine``.
        for line, gap in self.active_near[mine]:
            # Lines passing through the obstacle can never be completed.
            if gap & obstacle:
                continue

            # Convert the 1-hot bitmask ``gap`` (1 << dest) into its 0..15 square
            # index (e.g., 0b1000 has bit_length() == 4, so 4 - 1 == 3).
            dest = gap.bit_length() - 1
            # Extract the 6-bit piece stack for square ``dest`` from the 96-bit
            # board integer ``code``: shift right by ``6 * dest`` bits to align
            # square ``dest`` at bit 0, then mask with 63 (0b111111) to keep
            # only its 6 bits (2 bits each for Small, Medium, and Large).
            stack = (code >> (6 * dest)) & 63
            # Minimum size needed to occupy ``dest`` (must exceed top piece,
            # or 0 if empty). If Large (2) is on ``dest``, ``lowest == 3`` and
            # the ``range(3, 3)`` loop below executes 0 times.
            lowest = top[stack][1] + 1 if stack else 0

            # Test each valid size from ``lowest`` up to Large (2).
            for size in range(lowest, 3):
                # Reserve drop never uncovers any board square, so it cannot
                # accidentally reveal an opponent winning line.
                if (stock >> (2 * size)) & 3:
                    # Use a piece from the player's reserve
                    # of the size ``size``.
                    return -1, dest, size

                # Otherwise check board moves when ``ALLOW_MOVES`` is enabled.
                if allow_moves:
                    # Bitmask of all squares where ``player`` currently has a
                    # visible top piece of ``size`` eligible to be lifted.
                    sources = mine & sizes[size]
                    # Iterate through each set bit in ``sources`` until 0.
                    while sources:
                        # Isolate the lowest set bit (1-hot mask of the next
                        # candidate source square) and clear it via XOR.
                        bit = sources & -sources
                        sources ^= bit
                        # Convert the 1-hot mask ``bit`` (1 << src) to its 0..15
                        # source square index.
                        src = bit.bit_length() - 1

                        # Extract slots strictly below ``size`` at ``src``.
                        below = (code >> (6 * src)) & ((1 << (2 * size)) - 1)
                        revealed = top[below][0]

                        # If our own piece lies underneath ``src``, ``src`` stays
                        # ours even if ``src`` is part of ``line``!
                        if revealed == player:
                            return src, dest, size

                        # If lifting ``src`` forfeits control of a square on
                        # ``line``, moving off ``line`` fails to complete it.
                        if bit & line:
                            continue

                        # Verify lifting ``src`` does not uncover an opponent
                        # winning line (which immediately awards the win to the
                        # opponent under Goblet Gobblers rules).
                        if not revealed or not active_wins[(theirs & ~gap) | bit]:
                            return src, dest, size
        return None

    # ------------------------------------------------------------------
    # Fast 2-Generation Cached Combinatorial Evaluation
    # ------------------------------------------------------------------
    def evaluate(self, code, mine, theirs, sizes, stock, other_stock, player):
        """Return an antisymmetric heuristic score from ``player``'s perspective.

        Evaluates material (reserves + board-top premiums), unblockable line
        potential, Large anchors(Large pieces on a winning line), 1-away winning
        threats, multi-threat forks, and pinning traps(opponent's piece cannot
        be move away without them loosing).

        Uses a **2-generation rotating cache** normalized to
        Player 1's perspective so midgame/endgame positions continue caching
        smoothly even after ``EVAL_CACHE_LIMIT`` entries are reached.

        Parameters:
            code (int): 96-bit packed board state.
            mine (int): 16-bit mask of squares topped by ``player``.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece masks.
            stock (int): 6-bit packed reserves of ``player``.
            other_stock (int): 6-bit packed reserves of opponent.
            player (int): Perspective player (1 or 2).

        Returns:
            int: Antisymmetric static evaluation from ``player``'s viewpoint.

        Side effects:
            Promotes hits from ``self.prev_eval_cache`` into ``self.eval_cache``
            and rotates ``eval_cache -> prev_eval_cache`` upon reaching
            ``EVAL_CACHE_LIMIT``.
        """
        # Normalize cache key to Player 1's viewpoint: ``(code, p1_stock, p2_stock)``.
        cache_key = (code, stock, other_stock) if player == 1 else (code, other_stock, stock)

        # Check the newer, active cache dictionary
        cached = self.eval_cache.get(cache_key)
        if cached is not None:
            return cached if player == 1 else -cached

        # If not found in the current cache, check the previous cache and copy
        # any match into the current cache so frequently visited positions 
        # survive the next rotation.
        cached = self.prev_eval_cache.get(cache_key)
        if cached is not None:
            if len(self.eval_cache) < EVAL_CACHE_LIMIT:
                self.eval_cache[cache_key] = cached
            return cached if player == 1 else -cached

        total = 0
        s0, s1, s2 = sizes
        allow_moves = self.allow_moves
        top = self.top
        active_lines = self.active_lines
        win_len = self.win_length

        # Score both sides identically (``player`` with +1, opponent with -1) so
        # the evaluation is strictly antisymmetric (``eval(P2) == -eval(P1)``).
        for owned, opposing, reserve, side, sign in (
            (mine, theirs, stock, player, 1),
            (theirs, mine, other_stock, 3 - player, -1),
        ):
            # Unpack 2-bit reserve counts (0..3).
            res_small = reserve & 3
            res_med = (reserve >> 2) & 3
            res_large = reserve >> 4

            # Count visible top pieces on the board by size.
            c0 = (owned & s0).bit_count()
            c1 = (owned & s1).bit_count()
            c2 = (owned & s2).bit_count()

            # Material score: reserves (100/220/480) + board-top premiums (140/320/600).
            score = (
                100 * res_small + 220 * res_med + 480 * res_large
                + 140 * c0 + 320 * c1 + 600 * c2
            )

            # Bitmask of distinct destination squares where ``side`` has a 1-away threat.
            threats = 0
            # Available Large and Medium attackers to gobble opponent blockers
            # (``avail_large`` is exact; ``avail_med`` ignores hidden buried Mediums).
            avail_large = res_large + (c2 if allow_moves else 0)
            avail_med = res_med + (c1 if allow_moves else 0)

            # Evaluate each unobstructed winning line on the board.
            for line in active_lines:
                held = owned & line # If we have at least one piece on the line
                if not held:
                    continue # Nothing to score if we have no pieces
                gaps = line ^ held
                blockers = opposing & gaps

                # **Combinatorial Unblockability Pruning:**
                # Skip lines blocked by an opponent Large (cannot be gobbled),
                # or containing more Medium/total blockers than ``side`` can cover.
                # Note: skipping early here assumes Large blockers stay put (even
                # with ``ALLOW_MOVES=True``) and also bypasses the pinning-trap
                # check below when the blocker on a 1-away line is Large (or an
                # un-gobbleable Medium).
                if blockers & s2:
                    continue
                med_blockers = (blockers & s1).bit_count()
                if med_blockers > avail_large:
                    continue
                small_blockers = (blockers & s0).bit_count()
                if med_blockers + small_blockers > avail_large + avail_med:
                    continue

                # Score this line according to the active game rule (``win_len``
                # is 4 for 4-in-a-row mode, or 3 for 3-in-a-row mode).
                if win_len == 4:
                    # Look up 4-cell line value by (pieces held, opponent blockers),
                    # then add +350 for each un-gobbleable Large anchor on the line.
                    score += HB_WEIGHTS_4[held.bit_count()][blockers.bit_count()]
                    score += 350 * (held & s2).bit_count()
                else:
                    # 3-in-a-row mode: add base 3-cell line weight + 450 per Large
                    # anchor, then scale down by the blocker attenuation factor
                    # (fixed-point *1000, converted back via // 1000).
                    val = LINE_WEIGHTS_3[held.bit_count()] + 450 * (held & s2).bit_count()
                    score += (val * BLOCKER_FACTOR_3[blockers.bit_count()]) // 1000

                # Single-gap check: ``gaps & (gaps - 1) == 0 and gaps`` holds iff
                # ``gaps`` has exact popcount 1 (1 move away from winning ``line``).
                if not (gaps & (gaps - 1)) and gaps:
                    # ``dest``: 0..15 square index of the single missing gap.
                    dest = gaps.bit_length() - 1
                    # ``ds`` ("destination stack"): 6-bit packed stack at ``dest`` (0 if empty).
                    ds = (code >> (6 * dest)) & 63
                    # ``dh`` ("destination height"): top piece size at ``dest`` (0=S, 1=M, 2=L), or -1 if empty.
                    dh = top[ds][1] if ds else -1
                    # ``lr`` ("largest reserve"): largest piece size in ``side``'s reserve (2, 1, or 0), or -1 if none.
                    lr = 2 if res_large else (1 if res_med else (0 if res_small else -1))

                    # Check whether a reserve piece or an off-line board piece is
                    # strictly taller than ``dh`` so the threat is actually executable.
                    ct = lr > dh
                    if not ct and allow_moves:
                        for mask in sizes[dh + 1:]:
                            if owned & ~line & mask:
                                ct = True
                                break
                    if ct:
                        # Record the threatened destination bit (deduplicating
                        # threats targeting the same square along different lines).
                        threats |= gaps

                    # Pinning trap: opponent blocker at ``dest`` sits directly over
                    # one of ``side``'s own pieces, pinning that blocker in place.
                    if blockers and allow_moves:
                        below = ds & ((1 << (2 * dh)) - 1)
                        if top[below][0] == side:
                            # Award a bous if it is a pinning trap.
                            score += 2400

            # Award threat bonus: >= 2 distinct threat cells (fork) vs 1 threat.
            tc = threats.bit_count()
            if tc >= 2:
                score += 12000
            elif tc == 1:
                score += 4200
            total += sign * score

        # **2-Generation Cache Rotation:**
        # When the active table reaches capacity, shift it to ``prev_eval_cache``
        # (dropping the older generation) and open a fresh ``eval_cache`` instead
        # of freezing permanently like a fixed-cap dictionary.
        # Rotate generation cleanly instead of freezing on capacity
        if len(self.eval_cache) >= EVAL_CACHE_LIMIT:
            self.prev_eval_cache = self.eval_cache
            self.eval_cache = {}
        self.eval_cache[cache_key] = total if player == 1 else -total
        return total

    # ------------------------------------------------------------------
    # Move Generation
    # ------------------------------------------------------------------
    def generate_captures(self, mine, theirs, sizes, stock):
        """Generate opponent-gobbling captures for quiescence search, sorted best-first.

        Moves are ordered using the MVV-LVA heuristic (Most Valuable Victim -
        Least Valuable Attacker): prioritize gobbling larger opponent pieces
        (Medium before Small) using the smallest attacker needed (save Large
        pieces when a Medium can make the capture), while also preferring
        reserve placements and central squares.

        Only captures targeting opponent top pieces (Medium or Small) are
        generated; quiet moves and self-covers are omitted to keep quiescence
        search fast and bounded.

        Parameters:
            mine (int): 16-bit mask of squares topped by current player.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece masks.
            stock (int): 6-bit packed reserves of current player.

        Returns:
            list[tuple[int, int, int, int]]: Descending-sorted list of
                ``(priority, src, dest, size)`` tuples, where ``src == -1``
                denotes a reserve placement.
        """
        moves = []
        s0, s1, _ = sizes
        opp_s0, opp_s1 = theirs & s0, theirs & s1
        # Medium (1) can capture opponent Small; Large (2) can capture S or M.
        targets_by_size = (0, opp_s0, opp_s0 | opp_s1)
        allow_moves = self.allow_moves
        centrality = self.centrality

        # Only Large (2) and Medium (1) pieces can gobble another piece.
        for size in (2, 1):
            # Bitmask of all opponent squares that a piece of ``size`` can cover.
            targets = targets_by_size[size]
            if not targets:
                continue

            # All friendly top pieces of ``size`` on the board (if board moves
            # are allowed), and our remaining reserve count (0..3) of ``size``.
            sources = mine & sizes[size] if allow_moves else 0
            place = (stock >> (2 * size)) & 3
            rem_targets = targets

            # Iterate over every valid opponent target square bit.
            while rem_targets:
                # Extract lowest set bit -> 0..15 destination index.
                gap = rem_targets & -rem_targets
                rem_targets ^= gap
                dest = gap.bit_length() - 1
                # 1 if capturing an opponent Medium, 0 if capturing a Small.
                victim_size = 1 if (gap & opp_s1) else 0

                # Build MVV-LVA priority integer (higher = searched earlier):
                #   (victim_size << 8)    -> +256 for Medium victim, 0 for Small
                #   + 64 (reserve only)   -> prefer dropping from reserve over moving
                #   + (centrality << 2)   -> +0 (corner), +4 (edge), or +8 (center)
                #   + (2 - size)          -> +1 for Medium attacker, +0 for Large
                #                            (saves Large pieces when Medium suffices)
                if place:
                    # Emit reserve capture (src = -1).
                    moves.append(((victim_size << 8) + 64 + (centrality[dest] << 2) + (2 - size), -1, dest, size))

                # Emit one board-move capture for each friendly piece of ``size``.
                # (``mine`` and ``theirs`` never overlap, so ``src != dest``.)
                remaining = sources
                while remaining:
                    bit = remaining & -remaining
                    remaining ^= bit
                    moves.append(((victim_size << 8) + (centrality[dest] << 2) + (2 - size), bit.bit_length() - 1, dest, size))

        if len(moves) > 1:
            moves.sort(reverse=True)
        return moves

    def generate_ordered(self, mine, theirs, sizes, stock, threat, k0, k1, history_map, exclude=None):
        """Generate and heuristically order all remaining legal moves.

        Strong move ordering enables alpha-beta pruning and PVS to find cutoffs
        rapidly on the earliest moves instead of exploring full subtrees.

        Parameters:
            mine (int): 16-bit mask of squares topped by current player.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece masks.
            stock (int): 6-bit packed reserves of current player.
            threat (tuple[int, int, int] | None): Opponent's immediate winning
                move ``(src, dest, size)`` if any, or ``None``.
            k0 (tuple[int, int, int] | None): Primary killer move at this ply.
            k1 (tuple[int, int, int] | None): Secondary killer move at this ply.
            history_map (dict): Current player's history heuristic dictionary.
            exclude (tuple[int, int, int] | None): TT preferred move already
                searched in Stage 1, skipped here to avoid duplicate search.

        Returns:
            list[tuple[int, int, int]]: Moves ``(src, dest, size)`` sorted from
                highest heuristic priority to lowest.
        """
        s0, s1, s2 = sizes
        # Small (0) can only land on empty, unobstructed squares.
        destinations = self.open_squares & ~(s0 | s1 | s2)
        allow_moves = self.allow_moves
        centrality = self.centrality
        threat_dest = threat[1] if threat is not None else -1
        threat_src = threat[0] if threat is not None else -1

        scored = []
        # Process sizes 0 -> 1 -> 2, incrementally expanding ``destinations``
        # at the end of each pass so larger pieces can gobble smaller top pieces.
        for size in range(3):
            sources = mine & sizes[size] if allow_moves else 0
            place = (stock >> (2 * size)) & 3
            targets = destinations
            while targets:
                gap = targets & -targets
                targets ^= gap
                dest = gap.bit_length() - 1

                # Boost moves that block the opponent's threat destination or
                # cover the piece they needed to move.
                is_threat_block = (dest == threat_dest or dest == threat_src)
                if gap & theirs:
                    # Prefer gobbling opponent Medium (90k) over Small (75k).
                    victim_bonus = 90_000 if (gap & s1) else 75_000
                elif gap & mine:
                    # Penalize covering our own piece (-25k).
                    victim_bonus = -25_000
                else:
                    victim_bonus = 0

                base = (2_000_000 if is_threat_block else 0) + victim_bonus + centrality[dest] * 200 + size * 100

                if place:
                    m = (-1, dest, size)
                    if m != exclude:
                        # Reserve placements get +8,000 over board shuffles, plus
                        # history score and dual killer bonuses (1M / 500k).
                        sc = base + 8_000 + history_map.get(m, 0)
                        if m == k0:
                            sc += 1_000_000
                        elif m == k1:
                            sc += 500_000
                        scored.append((sc, m))

                # Generate and score all board moves from our visible pieces of
                # ``size`` (``sources``) to ``dest``. Skips ``exclude`` (already
                # tested in Stage 1) and adds history + killer bonuses for sorting.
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

            # Include pieces of ``size`` as legal targets for ``size + 1``.
            destinations |= sizes[size]

        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    def generate_raw(self, mine, sizes, stock):
        """Return an unordered list of all legal ``(src, dest, size)`` moves.

        Only used in two places where move sorting is not needed:
        1. At the start of ``step()`` to check if we have any legal moves left
           and to grab ``moves[0]`` as a safe backup move if depth 1 times out.
        2. Inside ``search()`` when ``ALLOW_MOVES=False`` and the current
           player has no placements: checks if the opponent also has no moves
           (a draw) or still has moves (so the current player just passes).

        Parameters:
            mine (int): 16-bit mask of squares topped by the player.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece masks.
            stock (int): 6-bit packed reserves of the player.

        Returns:
            list[tuple[int, int, int]]: Unordered list of ``(src, dest, size)``
                moves (``src == -1`` for reserve drops).
        """
        moves = []
        s0, s1, s2 = sizes
        destinations = self.open_squares & ~(s0 | s1 | s2)
        allow_moves = self.allow_moves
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
            destinations |= sizes[size]
        return moves

    # ------------------------------------------------------------------
    # Quiescence & PVS with Safe LMR + Threat Extensions
    # ------------------------------------------------------------------
    def quiescence(self, code, mine, theirs, sizes, stock, other_stock, player, ply, alpha, beta, q_depth=2):
        """Resolve volatile opponent-gobbling exchanges past depth 0 to curb horizon errors.

        Extends tactical capture chains up to ``q_depth=2`` plies beyond the
        main search horizon so unstable tactical positions are not mis-scored by
        static evaluation (the *horizon effect*).

        - **Negamax convention:** Instead of separate ``min`` and ``max``
          functions like classic Minimax, Negamax uses a single function that
          always maximizes from the *current* player's perspective. Because the
          game is zero-sum (``score_A == -score_B``), each recursive call swaps
          players, flips and negates the bounds ``(-beta, -alpha)``, and negates
          the child's returned score.
        - **"Stand-pat" baseline:** Because quiescence only generates captures
          (gobbles), we assume the player is not forced to make a bad capture
          and has at least one quiet move that preserves roughly the current
          static evaluation (``stand_pat = evaluate(...)``). This sets a floor
          (raising ``alpha`` or cutting off immediately if ``stand_pat >= beta``)
          so only captures that *improve* on standing pat are accepted.

        Parameters:
            code (int): 96-bit packed board state.
            mine (int): 16-bit mask of squares topped by ``player``.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece masks.
            stock (int): 6-bit packed reserves of ``player``.
            other_stock (int): 6-bit packed reserves of opponent.
            player (int): Side to move (1 or 2).
            ply (int): Current ply count from game start.
            alpha (int | float): Lower bound guaranteed for ``player``.
            beta (int | float): Upper bound (cutoff threshold).
            q_depth (int): Remaining capture plies allowed (default 2).

        Returns:
            int | float: Quiescence score from ``player``'s perspective.

        Raises:
            SearchTimeout: If ``perf_counter() >= self.deadline``.
        """
        # Periodic timeout check every 128 quiescence nodes.
        self.nodes += 1
        if (self.nodes & 127) == 0 and perf_counter() >= self.deadline:
            raise SearchTimeout

        # Check terminal winning lines first.
        mate = MATE_SCORE - ply
        if self.active_wins[mine]:
            return mate
        if self.active_wins[theirs]:
            return -mate

        # Stand-pat baseline: static evaluation assuming a non-losing quiet option.
        stand_pat = self.evaluate(code, mine, theirs, sizes, stock, other_stock, player)
        if stand_pat >= beta:
            # Fail-hard beta cutoff: already too strong for the opponent to allow.
            return beta
        if stand_pat > alpha:
            # Raise guaranteed floor ``alpha`` to ``stand_pat``.
            alpha = stand_pat

        # Stop extending once capture depth budget is exhausted.
        # (Returning ``stand_pat`` when ``stand_pat <= alpha`` acts fail-soft
        # and remains sound at the parent.)
        if q_depth <= 0:
            return stand_pat

        tactical_moves = self.generate_captures(mine, theirs, sizes, stock)
        if not tactical_moves:
            return stand_pat

        s0, s1, s2 = sizes
        opp = 3 - player
        bits = self.bits
        top = self.top
        active_wins = self.active_wins

        # Try each capture in MVV-LVA priority order.
        for _, src, dest, size in tactical_moves:
            dest_bit = bits[dest]
            not_dest = ~dest_bit
            cs0, cs1, cs2 = s0 & not_dest, s1 & not_dest, s2 & not_dest
            if size == 0:
                cs0 |= dest_bit
            elif size == 1:
                cs1 |= dest_bit
            else:
                cs2 |= dest_bit

            # Place our piece of ``size`` onto ``dest`` on the child bitboards:
            # - ``child_code``: write ``player`` into ``dest``'s ``size`` slot
            #   (bitwise OR works because that 2-bit slot is guaranteed to be 00).
            # - ``child_mine`` / ``child_theirs``: transfer top-piece control
            #   of ``dest`` from the opponent to ``player``.
            # - ``remaining``: copy ``stock`` (decremented below if from reserve).
            child_code = code | (player << (6 * dest + 2 * size))
            child_mine = mine | dest_bit
            child_theirs = theirs & not_dest
            remaining = stock

            if src < 0:
                # Reserve gobble: decrement 2-bit stock count for ``size``.
                remaining -= 1 << (2 * size)
            else:
                # Board move gobble: clear lifted piece from ``src`` and update
                # whatever piece is uncovered underneath.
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
                            # Skip captures that uncover an opponent winning line.
                            continue
                if revealed:
                    if revealed_size == 0:
                        cs0 |= source_bit
                    elif revealed_size == 1:
                        cs1 |= source_bit
                    else:
                        cs2 |= source_bit

            # Negamax recursion with swapped player perspective and negated bounds.
            score = -self.quiescence(
                child_code, child_theirs, child_mine, (cs0, cs1, cs2),
                other_stock, remaining, opp, ply + 1, -beta, -alpha, q_depth - 1
            )
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score

        return alpha

    def search(self, code, mine, theirs, sizes, stock, other_stock, player, ply, depth, alpha, beta, ext_left=2):
        """Negamax PVS with normalized TT, Safe LMR (count guard), and threat extensions.

        Combines:
        1. **Alpha-Beta Pruning** & **Negamax** formulation.
        2. **Transposition Table** with ply-normalized mate scores and strict
           depth-preferred replacement (no shallow overwrites).
        3. **Principal Variation Search (PVS)**: full-window first move followed
           by zero-window ``[-alpha - 1, -alpha]`` probes and full-window
           re-searches on fail-highs inside ``(alpha, beta)``.
        4. **Safe LMR with Exact Near-Line Count Guard**: protects moves that
           increase ``len(active_near[mine])`` so fork-creating quiet moves are
           searched at full depth.
        5. **Horizon Threat Extension**: extends +1 ply at ``depth == 1`` when
           defending an immediate opponent win (bounded by ``ext_left``).

        Parameters:
            code (int): 96-bit packed board state.
            mine (int): 16-bit mask of squares topped by ``player``.
            theirs (int): 16-bit mask of squares topped by opponent.
            sizes (tuple[int, int, int]): ``(s0, s1, s2)`` top-piece masks.
            stock (int): 6-bit packed reserves of ``player``.
            other_stock (int): 6-bit packed reserves of opponent.
            player (int): Side to move (1 or 2).
            ply (int): Current ply count from start of game.
            depth (int): Remaining full-width search plies.
            alpha (int | float): Lower bound guaranteed for ``player``.
            beta (int | float): Upper bound (cutoff threshold).
            ext_left (int): Remaining threat extensions allowed on this branch.

        Returns:
            tuple[int | float, tuple[int, int, int] | None]: ``(best_val, best_move)``
                fail-soft score and best ``(src, dest, size)`` move tuple.

        Raises:
            SearchTimeout: When the per-step wall-clock deadline expires.
        """
        # Periodic wall-clock check every 64 nodes.
        self.nodes += 1
        if (self.nodes & 63) == 0 and perf_counter() >= self.deadline:
            raise SearchTimeout

        # Base terminal checks: winning line on board or 100-ply draw cap.
        mate = MATE_SCORE - ply
        if self.active_wins[mine]:
            return mate, None
        if self.active_wins[theirs]:
            return -mate, None
        if ply >= constants.MAX_PLIES:
            return 0, None

        # **Transposition Table Probe:**
        # Key omits ``ply`` and ``ext_left`` so transpositions across depths and
        # turns share cached subtrees. Mate scores are un-normalized back to the
        # current ``ply`` after retrieval.
        key = (code, stock, other_stock, player)
        entry = self.table.get(key)
        preferred = None
        if entry:
            entry_depth, entry_value, bound, preferred = entry
            if abs(entry_value) > MATE_SCORE - constants.MAX_PLIES:
                entry_value = (entry_value - ply) if entry_value > 0 else (entry_value + ply)
            if entry_depth >= depth:
                if bound == EXACT:
                    return entry_value, preferred
                if bound == LOWER and entry_value >= beta:
                    return entry_value, preferred
                if bound == UPPER and entry_value <= alpha:
                    return entry_value, preferred

        # O(1) immediate win-in-1 check before move generation or quiescence.
        win = self.winning_move(code, mine, theirs, sizes, stock, player)
        if win is not None:
            return mate - 1, win

        # **Leaf Horizon (depth == 0):**
        # Run capture quiescence search and cache depth-0 result if no deeper
        # TT entry exists for this key.
        if depth == 0:
            val = self.quiescence(code, mine, theirs, sizes, stock, other_stock, player, ply, alpha, beta)
            bound = UPPER if val <= alpha else (LOWER if val >= beta else EXACT)
            norm_val = val
            if abs(val) > MATE_SCORE - constants.MAX_PLIES:
                norm_val = (val + ply) if val > 0 else (val - ply)
            # Fixed vs julia12: unconditionally caches depth-0 entries when
            # absent or <= 0 (memory is instead pruned between turns in step()).
            if not entry or entry[0] <= 0:
                self.table[key] = (0, norm_val, bound, None)
            return val, None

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
        # When facing an immediate opponent win at ``depth == 1`` with extension
        # budget remaining, keep ``next_depth = 1`` instead of dropping to 0 so
        # one full-width reply verifies whether the defense holds.
        opponent_threat = self.winning_move(code, theirs, mine, sizes, other_stock, opp)
        in_threat = opponent_threat is not None
        if in_threat and depth == 1 and ext_left > 0:
            next_depth = 1
            child_ext = ext_left - 1
        else:
            next_depth = depth - 1
            child_ext = ext_left

        # **Stage 1: Test TT Preferred Move Before Generating Siblings**
        # If the cached best move from a prior search causes a beta cutoff, we
        # return immediately without paying to generate/sort the remaining moves.
        # Stage 1: Test TT preferred move before generating siblings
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
                            # Lifting exposes an opponent winning line -> immediate loss.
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
                # First move always receives the full ``[alpha, beta]`` window.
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
                # Beta cutoff on TT move: update history and cache LOWER bound
                # only if no deeper entry already exists (``depth >= entry[0]``).
                history_map[preferred] = history_map.get(preferred, 0) + depth * depth
                norm_best = best_val
                if abs(best_val) > MATE_SCORE - constants.MAX_PLIES:
                    norm_best = (best_val + ply) if best_val > 0 else (best_val - ply)
                if not entry or depth >= entry[0]:
                    self.table[key] = (depth, norm_best, LOWER, best_move)
                return best_val, best_move

        # **Stage 2: Generate and Order Remaining Moves**
        # Stage 2: Order remaining moves
        ordered_moves = self.generate_ordered(
            mine, theirs, sizes, stock, opponent_threat,
            killers[0], killers[1], history_map, exclude=preferred
        )

        # If no legal moves exist (and no TT move was searched), handle game
        # termination (``ALLOW_MOVES=True`` loses) or pass/exhausted draw
        # (``ALLOW_MOVES=False``).
        if not ordered_moves and not searched_any:
            if self.allow_moves:
                return -mate, None
            if not self.generate_raw(theirs, sizes, other_stock):
                return 0, None
            val, _ = self.search(code, theirs, mine, sizes, other_stock, stock,
                                 opp, ply + 1, next_depth, -beta, -alpha, child_ext)
            return -val, None

        k0, k1 = killers
        # PV node iff search window is wider than 1 integer unit.
        is_pv = (beta - alpha) > 1
        # Protect first 8 siblings in PV nodes, first 5 in zero-window nodes.
        lmr_min_idx = 8 if is_pv else 5
        # Exact count of 1-away near-line configurations before moving, used by
        # ``julia13``'s fork-safe LMR guard below.
        num_near_before = len(active_near[mine])

        # Search all remaining ordered moves.
        for move in ordered_moves:
            src, dest, size = move
            dest_bit = bits[dest]
            not_dest = ~dest_bit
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
                    # First searched move receives full ``[alpha, beta]`` window.
                    val, _ = self.search(
                        child_code, child_theirs, child_mine, child_sizes,
                        other_stock, remaining, opp, ply + 1, next_depth, -beta, -alpha, child_ext
                    )
                    val = -val
                else:
                    # **Safe LMR with Exact Near-Line Count Guard:**
                    # Only reduce quiet late moves when:
                    # - ``depth >= 3`` and ``move_count >= lmr_min_idx``
                    # - not defending an immediate mate-in-1 (``not in_threat``)
                    # - not a capture (``not is_gobble``)
                    # - not a killer move (``k0`` or ``k1``)
                    # - ``len(active_near[child_mine]) <= num_near_before``:
                    #   unlike a simple boolean flag, checking the exact near-line
                    #   count ensures that even if ``player`` already had one
                    #   1-away line, a quiet move creating a *second* simultaneous
                    #   near-line (a fork) is NOT reduced!
                    # Safe LMR with exact near-line count guard (protects new double-threats/forks)
                    do_lmr = (
                        depth >= 3
                        and move_count >= lmr_min_idx
                        and not in_threat
                        and not is_gobble
                        and move != k0
                        and move != k1
                        and len(active_near[child_mine]) <= num_near_before
                    )
                    if do_lmr:
                        # Reduce by 2 plies for very late moves at depth >= 5,
                        # else by 1 ply; clamp to >= 1 so search still enters
                        # at least 1 full ply before quiescence.
                        red = 2 if (depth >= 5 and move_count >= 14) else 1
                        red_depth = next_depth - red
                        if red_depth < 1:
                            red_depth = 1
                        # Reduced zero-window probe.
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, red_depth, -alpha - 1, -alpha, child_ext
                        )
                        val = -val
                        if val > alpha:
                            # Reduced search unexpectedly beat ``alpha``; re-search
                            # at full ``next_depth`` (null window) to verify.
                            val, _ = self.search(
                                child_code, child_theirs, child_mine, child_sizes,
                                other_stock, remaining, opp, ply + 1, next_depth, -alpha - 1, -alpha, child_ext
                            )
                            val = -val
                    else:
                        # Standard PVS zero-window probe ``[-alpha - 1, -alpha]``.
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, next_depth, -alpha - 1, -alpha, child_ext
                        )
                        val = -val

                    # PVS full-window re-search if null-window probe beat ``alpha``
                    # while remaining strictly below ``beta`` inside a PV window.
                    if alpha < val < beta:
                        val, _ = self.search(
                            child_code, child_theirs, child_mine, child_sizes,
                            other_stock, remaining, opp, ply + 1, next_depth, -beta, -alpha, child_ext
                        )
                        val = -val

            searched_any = True
            move_count += 1
            if val > best_val:
                best_val = val
                best_move = move
            if val > alpha:
                alpha = val
            if alpha >= beta:
                # Beta cutoff: update dual killer slots and quadratic history score.
                if move != k0:
                    self.killer_moves[ply] = (move, k0)
                history_map[move] = history_map.get(move, 0) + depth * depth
                break

        # Store TT entry using strict depth-preferred replacement: insert if new,
        # or replace only if ``depth >= entry[0]`` so shallow searches never
        # overwrite deeper cached entries.
        bound = UPPER if best_val <= initial_alpha else (LOWER if best_val >= beta else EXACT)
        norm_best = best_val
        if abs(best_val) > MATE_SCORE - constants.MAX_PLIES:
            norm_best = (best_val + ply) if best_val > 0 else (best_val - ply)

        if not entry or depth >= entry[0]:
            self.table[key] = (depth, norm_best, bound, best_move)

        return best_val, best_move

    # ------------------------------------------------------------------
    # Step Interface
    # ------------------------------------------------------------------
    def step(self, board, reserves, player, opponent):
        """Run iterative-deepening PVS within 1.78s and return a ``Move``.

        Handles between-turn TT maintenance, history aging, bitboard encoding,
        instant root win detection, iterative deepening with timeout recovery,
        and conversion back to ``helpers.Move``.

        Parameters:
            board (np.ndarray): Fresh copy of the (4, 4, 3) int8 board.
            reserves (np.ndarray): Fresh copy of the (3, 3) int8 reserves.
            player (int): This agent's player ID (1 or 2).
            opponent (int): Opponent's player ID (2 or 1).

        Returns:
            Move | None: Chosen ``helpers.Move`` object, or ``None`` if no
                legal moves exist.
        """
        # Set wall-clock deadline (1.78s, or 0.22s below ``STEP_TIME_LIMIT``).
        self.deadline = perf_counter() + min(TIME_BUDGET, constants.STEP_TIME_LIMIT - 0.22)
        self.nodes = 0
        self.completed_depth = 0
        # Clear killer moves since ply indices shift by 2 each turn.
        self.killer_moves.clear()

        # **Bounded Between-Turn TT Pruning:**
        # When ``self.table`` exceeds ``TABLE_LIMIT`` (393,216), shed the
        # shallowest entries in cascading passes:
        # 1. Drop ``depth == 0`` entries (keep ``v[0] > 0``).
        # 2. If still over limit, drop ``depth == 1`` entries (keep ``v[0] > 1``).
        # 3. As a last resort, clear the table completely.
        # This preserves deep interior subtrees while capping memory usage.
        # Trim shallow TT entries between turns once TABLE_LIMIT is exceeded
        if len(self.table) > TABLE_LIMIT:
            self.table = {k: v for k, v in self.table.items() if v[0] > 0}
            if len(self.table) > TABLE_LIMIT:
                self.table = {k: v for k, v in self.table.items() if v[0] > 1}
                if len(self.table) > TABLE_LIMIT:
                    self.table.clear()

        # Age history scores by halving (``>> 1``) and deleting entries that hit 0.
        hmap = self.history[player]
        for k in list(hmap):
            v = hmap[k] >> 1
            if v:
                hmap[k] = v
            else:
                del hmap[k]

        # Compute 0-indexed game ply and increment per-agent turn counter.
        ply = 2 * self.turn_count + player - 1
        self.turn_count += 1

        # Encode state into bitboards and snapshot active rule flags/tables.
        code, self.obstacle, mine, theirs, sizes, stocks = self.encode(board, reserves, player)
        self.open_squares = self.full ^ self.obstacle
        self.allow_moves = constants.ALLOW_MOVES
        self.win_length = constants.WIN_LENGTH
        self.active_lines = tuple(line for line in self.lines[self.win_length] if not (line & self.obstacle))
        self.active_wins = self.wins[self.win_length]
        self.active_near = self.near[self.win_length]

        # Instant O(1) root win shortcut.
        win = self.winning_move(code, mine, theirs, sizes, stocks[0], player)
        if win is not None:
            src, dest, size = win
            return Move(None if src < 0 else self.cells[src], self.cells[dest], size)

        # Ensure at least one move exists and set safe fallback before search.
        moves = self.generate_raw(mine, sizes, stocks[0])
        if not moves:
            return None

        best_move = moves[0]

        # **Iterative Deepening Loop:**
        # Search depths 1, 2, ... up to remaining game plies, keeping ``best_move``
        # only from fully completed depths and stopping early on forced mate.
        for depth in range(1, constants.MAX_PLIES - ply + 1):
            try:
                score, move = self.search(
                    code, mine, theirs, sizes, *stocks,
                    player, ply, depth, -inf, inf
                )
            except SearchTimeout:
                break

            if move is not None:
                best_move = move
                self.completed_depth = depth

            if abs(score) >= MATE_SCORE - constants.MAX_PLIES:
                break

        # Convert internal ``(src, dest, size)`` to ``helpers.Move``.
        src, dest, size = best_move
        return Move(None if src < 0 else self.cells[src], self.cells[dest], size)
