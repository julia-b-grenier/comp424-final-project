"""Exact D4 board symmetry and 3-orbit obstacle canonicalization for 4x4 Goblet Gobblers.

All 16 obstacle positions on a 4x4 board collapse under the 8 dihedral symmetries (D4)
into exactly 3 canonical obstacle orbits:
  - Orbit 0 (Corner): canonical obstacle at (0, 0) [idx 0],  9 unique symmetric cell roles
  - Orbit 1 (Edge):   canonical obstacle at (0, 1) [idx 1], 15 unique symmetric cell roles
  - Orbit 2 (Center): canonical obstacle at (1, 1) [idx 5],  9 unique symmetric cell roles
Total unique (obs_orbit, sym_cell) roles = 33.
"""
from __future__ import annotations

N = 4

def _apply_rc(r: int, c: int, t: int) -> tuple[int, int]:
    """Apply dihedral symmetry t in 0..7 to (r, c) on a 4x4 board."""
    if t == 0:
        return r, c
    if t == 1:
        return c, 3 - r
    if t == 2:
        return 3 - r, 3 - c
    if t == 3:
        return 3 - c, r
    if t == 4:
        return c, r
    if t == 5:
        return r, 3 - c
    if t == 6:
        return 3 - c, 3 - r
    return 3 - r, c


# Inverse symmetry index for t in 0..7: T_INV[t]
T_INV = (0, 3, 2, 1, 4, 5, 6, 7)

# Forward index map: CELL_MAP[t][idx] = transformed cell index 0..15
CELL_MAP: tuple[tuple[int, ...], ...] = tuple(
    tuple(_apply_rc(idx // 4, idx % 4, t)[0] * 4 + _apply_rc(idx // 4, idx % 4, t)[1] for idx in range(16))
    for t in range(8)
)

# Verify inverse consistency at import time
for _t in range(8):
    _inv = T_INV[_t]
    for _i in range(16):
        assert CELL_MAP[_inv][CELL_MAP[_t][_i]] == _i

# Canonical obstacle targets:
#   Orbit 0 (Corner): 0  -> (0, 0)
#   Orbit 1 (Edge):   1  -> (0, 1)
#   Orbit 2 (Center): 5  -> (1, 1)
ORBIT_CANON_CELL = (0, 1, 5)
ORBIT_NAMES = ("corner", "edge", "center")

# Per raw obstacle index (0..15):
#   OBS_ORBIT[obs_idx]       -> 0, 1, or 2
#   OBS_TRANSFORMS[obs_idx]  -> tuple of D4 transforms t mapping obs_idx -> canonical cell
#   OBS_PRIMARY_T[obs_idx]   -> primary transform t mapping obs_idx -> canonical cell
OBS_ORBIT: list[int] = [0] * 16
OBS_TRANSFORMS: list[tuple[int, ...]] = [() for _ in range(16)]
OBS_PRIMARY_T: list[int] = [0] * 16

for _obs in range(16):
    _r, _c = divmod(_obs, 4)
    if _r in (0, 3) and _c in (0, 3):
        _orb, _target = 0, 0
    elif _r in (1, 2) and _c in (1, 2):
        _orb, _target = 2, 5
    else:
        _orb, _target = 1, 1
    _ts = tuple(_t for _t in range(8) if CELL_MAP[_t][_obs] == _target)
    assert len(_ts) >= 1
    OBS_ORBIT[_obs] = _orb
    OBS_TRANSFORMS[_obs] = _ts
    OBS_PRIMARY_T[_obs] = _ts[0]

# Build symmetry-folded cell IDs (0..32) within each canonical obstacle orbit.
# For Orbit 0 ((0,0)) and Orbit 2 ((1,1)), self-reflection (r,c)<->(c,r) maps pairs to the same role.
# For Orbit 1 ((0,1)), no nontrivial symmetry fixes (0,1), so all 15 non-obstacle cells are unique.
_ORBIT_SELF_SYM = (
    (0, 4),   # Orbit 0: identity + transpose
    (0,),     # Orbit 1: identity only
    (0, 4),   # Orbit 2: identity + transpose
)

_CANON_TO_SYM: dict[tuple[int, int], int] = {}
SYM_CELL_INFO: list[tuple[int, tuple[int, ...]]] = []

_next_sym_id = 0
for _orb in range(3):
    _canon_obs = ORBIT_CANON_CELL[_orb]
    _seen = set()
    for _cidx in range(16):
        if _cidx == _canon_obs or _cidx in _seen:
            continue
        _group = sorted({CELL_MAP[_t][_cidx] for _t in _ORBIT_SELF_SYM[_orb]})
        for _g in _group:
            _seen.add(_g)
            _CANON_TO_SYM[(_orb, _g)] = _next_sym_id
        SYM_CELL_INFO.append((_orb, tuple(_group)))
        _next_sym_id += 1

NUM_SYM_CELLS = _next_sym_id  # 9 + 15 + 9 = 33
assert NUM_SYM_CELLS == 33, f"Expected 33 sym cells, got {NUM_SYM_CELLS}"

# Direct lookup table: RAW_TO_SYM[obs_idx][raw_cell_idx] -> sym_cell_id in 0..32 (or -1 if obstacle)
RAW_TO_SYM: tuple[tuple[int, ...], ...] = tuple(
    tuple(
        -1 if cell_idx == obs_idx
        else _CANON_TO_SYM[(OBS_ORBIT[obs_idx], CELL_MAP[OBS_PRIMARY_T[obs_idx]][cell_idx])]
        for cell_idx in range(16)
    )
    for obs_idx in range(16)
)


def transform_code(code: int, t: int) -> int:
    """Transform a 96-bit packed board code under symmetry t in 0..7."""
    if t == 0:
        return code
    cmap = CELL_MAP[t]
    out = 0
    for i in range(16):
        stack = (code >> (6 * i)) & 63
        if stack:
            out |= stack << (6 * cmap[i])
    return out


def canonicalize_state(code: int, obs_idx: int) -> tuple[int, int]:
    """Return (min_canon_code, chosen_transform_t) across all D4 symmetries fixing canonical obstacle."""
    best_code = None
    best_t = 0
    for t in OBS_TRANSFORMS[obs_idx]:
        c = transform_code(code, t)
        if best_code is None or c < best_code:
            best_code = c
            best_t = t
    return best_code, best_t


def transform_move(move: tuple[int, int, int], t: int) -> tuple[int, int, int]:
    """Transform (src_idx, dest_idx, size) under symmetry t (src_idx = -1 preserved)."""
    src, dest, size = move
    cmap = CELL_MAP[t]
    return (-1 if src < 0 else cmap[src], cmap[dest], size)


def inverse_transform_move(move: tuple[int, int, int], t: int) -> tuple[int, int, int]:
    """Map canonical (src_idx, dest_idx, size) back to original board coordinates."""
    return transform_move(move, T_INV[t])
