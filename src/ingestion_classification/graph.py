"""
src/ingestion_classification/graph.py

Centralised skeleton graph definitions for all ingestion detection models.

All 27-node MediaPipe upper-body landmarks, their connectivity, and the
derived adjacency matrices used by ST-GCN++, 2s-AGCN, and PoseC3D live here
so every model and dataset module imports from a single source of truth.

Node layout
-----------
  0-4   Pose face     : nose, L-eye, R-eye, L-ear, R-ear
  5-10  Pose arms     : L-shoulder, R-shoulder, L-elbow, R-elbow, L-wrist, R-wrist
  11-14 FaceMesh mouth: upper-lip, lower-lip, L-corner, R-corner
  15-20 Left hand     : wrist, thumb, index, middle, ring, pinky
  21-26 Right hand    : wrist, thumb, index, middle, ring, pinky
"""

from __future__ import annotations

import numpy as np

# ── Topology constants ─────────────────────────────────────────────────────────
N_NODES   = 27
IN_CH     = 3     # (norm_x, norm_y, confidence)
N_SUBSETS = 3     # spatial partition subsets for ST-GCN++

# ── Undirected skeleton edges ──────────────────────────────────────────────────
EDGES: list[tuple[int, int]] = [
    # Head
    (0, 1), (0, 2),              # nose → L/R eye
    (1, 3), (2, 4),              # L/R eye → L/R ear
    # Mouth
    (0, 11), (11, 12),           # nose → upper_lip → lower_lip
    (11, 13), (11, 14),          # upper_lip → L/R corner
    # Torso
    (0, 5), (0, 6), (5, 6),     # nose → shoulders, shoulder bar
    # Arms with wrists
    (5, 7), (6, 8),              # shoulder → elbow
    (7, 9), (8, 10),             # elbow → L/R pose wrist
    # Left hand: pose wrist → hand wrist → fingertips
    (9, 15),                     # pose wrist → hand wrist
    (15, 16), (15, 17), (15, 18), (15, 19), (15, 20),
    (16, 17), (17, 18), (18, 19), (19, 20),
    # Right hand: pose wrist → hand wrist → fingertips
    (10, 21),                    # pose wrist → hand wrist
    (21, 22), (21, 23), (21, 24), (21, 25), (21, 26),
    (22, 23), (23, 24), (24, 25), (25, 26),
]

# ── Bone parents (directed tree for 2s-AGCN bone stream) ──────────────────────
# bone[v] = joint[v] - joint[BONE_PARENTS[v]]; root (0) → bone = 0
BONE_PARENTS: list[int] = [
    0,   # 0  nose           (root)
    0,   # 1  L-eye
    0,   # 2  R-eye
    1,   # 3  L-ear
    2,   # 4  R-ear
    0,   # 5  L-shoulder
    0,   # 6  R-shoulder
    5,   # 7  L-elbow
    6,   # 8  R-elbow
    7,   # 9  L-pose-wrist
    8,   # 10 R-pose-wrist
    0,   # 11 upper-lip
    11,  # 12 lower-lip
    11,  # 13 mouth-L
    11,  # 14 mouth-R
    9,   # 15 lh-wrist
    15,  # 16 lh-thumb
    15,  # 17 lh-index
    17,  # 18 lh-middle
    18,  # 19 lh-ring
    19,  # 20 lh-pinky
    10,  # 21 rh-wrist
    21,  # 22 rh-thumb
    21,  # 23 rh-index
    23,  # 24 rh-middle
    24,  # 25 rh-ring
    25,  # 26 rh-pinky
]

# ── Landmark pairs that swap on horizontal flip ────────────────────────────────
FLIP_PAIRS: list[tuple[int, int]] = [
    (1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (13, 14),
    (15, 21), (16, 22), (17, 23), (18, 24), (19, 25), (20, 26),
]


# ── Adjacency matrix constructors ─────────────────────────────────────────────

def build_adjacency() -> np.ndarray:
    """
    Symmetric-normalised adjacency with self-loops: D^{-½} A D^{-½}.
    Returns (N_NODES, N_NODES) float32.
    """
    A = np.zeros((N_NODES, N_NODES), dtype=np.float32)
    for i, j in EDGES:
        A[i, j] = A[j, i] = 1.0
    A += np.eye(N_NODES, dtype=np.float32)
    deg      = A.sum(axis=1)
    d_inv_sq = np.where(deg > 0, deg ** -0.5, 0.0)
    return d_inv_sq[:, None] * A * d_inv_sq[None, :]


def build_partition_adjacency() -> np.ndarray:
    """
    3-partition adjacency for ST-GCN++ (spatial configuration partitioning).

      A[0]: self-connections
      A[1]: centripetal edges (neighbour closer to root / torso)
      A[2]: centrifugal edges (neighbour further from root)

    Returns (N_SUBSETS, N_NODES, N_NODES) float32.
    """
    A_norm = build_adjacency()
    V = N_NODES

    # BFS distances from root (nose = node 0) over the undirected skeleton
    adj_bin = np.zeros((V, V), dtype=bool)
    for i, j in EDGES:
        adj_bin[i, j] = adj_bin[j, i] = True

    dist  = np.full(V, 999, dtype=int)
    dist[0] = 0
    queue = [0]
    while queue:
        node = queue.pop(0)
        for nb in range(V):
            if adj_bin[node, nb] and dist[nb] == 999:
                dist[nb] = dist[node] + 1
                queue.append(nb)

    A_parts = np.zeros((N_SUBSETS, V, V), dtype=np.float32)
    for i in range(V):
        for j in range(V):
            if A_norm[i, j] == 0:
                continue
            if i == j:
                A_parts[0, i, j] = A_norm[i, j]
            elif dist[j] <= dist[i]:    # j closer to root → centripetal
                A_parts[1, i, j] = A_norm[i, j]
            else:
                A_parts[2, i, j] = A_norm[i, j]

    return A_parts


# ── Cached matrices (computed once at import) ──────────────────────────────────
A_NORM  : np.ndarray = build_adjacency()
A_PARTS : np.ndarray = build_partition_adjacency()
