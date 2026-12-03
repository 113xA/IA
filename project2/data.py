"""Dataset handling and feature engineering for imitation learning.

What the data looks like (checked on ``pacman_dataset.pkl``):

* 30611 (GameState, action) pairs from 450 different mazes, all 20 x 10,
  with one or two ghosts. The test set holds 1600 other mazes.
* The expert never plays ``Stop``; there are no capsules and no scared
  ghosts. Only the four moves are therefore modelled.
* The expert behaves like a short adversarial search: the "first best
  move of a 3-move minimax" (see ``Lookahead``) matches 99.84% of its
  decisions. ``train.py`` prints this check (``expert_analysis``).

A GameState is turned into one flat float tensor made of consecutive
blocks (``split_input`` cuts it):

1. Per-move features, ``N_ACTIONS x N_ACTION_FEATURES`` (order North,
   South, East, West). Column 0 is the legal-move mask. Then come
   ``N_HAND_FEATURES`` hand-made features (food gain, ghost risk, ...)
   and ``N_SEARCH_FEATURES`` lookahead features per search depth.
2. ``N_GLOBAL_FEATURES`` features about the whole state: hand-made ones
   (``GLOBAL_HAND_COLUMNS``) then lookahead ones
   (``GLOBAL_SEARCH_COLUMNS``).
3. Only with ``with_grid=True``: maze channels, ``N_CHANNELS x GRID_W
   x GRID_H`` (walls, food, Pacman, ghosts, Pacman maze distance, ghost
   maze distance, ghost reach time, four ghost-heading maps). They feed
   the optional CNN branch of the network, used only by the ablation
   study (train.py), which found it unnecessary. The final model reads
   the ``INPUT_SIZE`` values of blocks 1 and 2.

Distances are maze distances (BFS through the corridors) unless the
feature name says Manhattan: walls make straight-line distances
misleading in Pacman.

Out of scope (absent from the data): capsules and scared ghosts. They
cause no crash, but a scared ghost is still treated as dangerous and
its half-step positions are rounded down.
"""

import pickle
from collections import OrderedDict, deque

import numpy as np
import torch
from torch.utils.data import Dataset

from pacman_module.game import Directions

# Fixed move order shared by the dataset, the network and the agent. It
# is also the order in which the game lists legal moves, which matters
# because the expert breaks ties in this order.
ACTIONS = [Directions.NORTH, Directions.SOUTH,
           Directions.EAST, Directions.WEST]
ACTION_TO_INDEX = {a: i for i, a in enumerate(ACTIONS)}
ACTION_VECTORS = [(0, 1), (0, -1), (1, 0), (-1, 0)]
REVERSE_INDEX = [1, 0, 3, 2]
N_ACTIONS = len(ACTIONS)

# Size of the maze window seen by the network. Every maze of the data is
# 20 x 10; a larger maze is cropped around Pacman, a smaller one padded
# with walls (see ``_window``).
GRID_W = 20
GRID_H = 10
N_CHANNELS = 11
PACMAN_CHANNEL = 2

# Lookahead depths. Depth 3 is the one that matches the expert; depths
# 1 and 2 are used by ``expert_analysis`` in train.py to show it, and
# add no measurable accuracy as features (``--cv``).
SEARCH_DEPTHS = (1, 2, 3)
DEEPEST = SEARCH_DEPTHS[-1]
N_SEARCH_FEATURES = 5
# Inside one depth block: minus the regret, is best, is first best,
# loses, wins (see ``_search_features``).
REGRET_OFFSET = 0
IS_BEST_OFFSET = 1
FIRST_BEST_OFFSET = 2
LOSES_OFFSET = 3
WINS_OFFSET = 4

N_HAND_FEATURES = 26
HAND_COLUMNS = slice(1, 1 + N_HAND_FEATURES)
SEARCH_COLUMNS = slice(1 + N_HAND_FEATURES, None)
N_ACTION_FEATURES = 1 + N_HAND_FEATURES \
    + N_SEARCH_FEATURES * len(SEARCH_DEPTHS)

# Global features: 8 hand-made ones, then 2 from the deepest lookahead.
N_GLOBAL_FEATURES = 10
GLOBAL_HAND_COLUMNS = slice(0, 8)
GLOBAL_SEARCH_COLUMNS = slice(8, 10)

ACTION_SIZE = N_ACTIONS * N_ACTION_FEATURES
INPUT_SIZE = ACTION_SIZE + N_GLOBAL_FEATURES
GRID_SIZE = N_CHANNELS * GRID_W * GRID_H
GRID_INPUT_SIZE = INPUT_SIZE + GRID_SIZE

# Scale for distances; value used for walls and unreachable cells.
DIST_SCALE = 30.0
UNREACHABLE = 999


def search_column(depth, offset):
    """Column of a lookahead feature in the per-move feature matrix."""
    return 1 + N_HAND_FEATURES \
        + N_SEARCH_FEATURES * SEARCH_DEPTHS.index(depth) + offset


class LRUCache:
    """Small least-recently-used cache with a bounded number of entries.

    States of one game share their maze, so distance maps are reused a
    lot; the bound keeps memory low on long runs.
    """

    def __init__(self, max_size):
        self.max_size = max_size
        self.items = OrderedDict()

    def get(self, key):
        """Return the cached value of ``key`` (None if absent)."""
        value = self.items.get(key)
        if value is not None:
            self.items.move_to_end(key)
        return value

    def put(self, key, value):
        """Store ``value`` under ``key``, dropping the oldest entry."""
        self.items[key] = value
        if len(self.items) > self.max_size:
            self.items.popitem(last=False)
        return value


# int16 maps of 20 x 10 cells: array payload ~20 MB at most (keys and
# numpy overhead add several times that).
_DISTANCES = LRUCache(50000)
_LOOKAHEADS = LRUCache(2000)    # one search object per maze


def bfs_distances(walls, walls_key, sources):
    """Return maze distances from the nearest of ``sources`` to each cell.

    Arguments:
        walls: boolean numpy array of shape (width, height).
        walls_key: hashable key identifying the maze (for the cache).
        sources: tuple or frozenset of (x, y) start cells (several for a
            multi-source search, e.g. all food cells).

    Returns:
        An int16 numpy array of shape (width, height); walls and
        unreachable cells hold ``UNREACHABLE``.
    """
    key = ("bfs", walls_key, frozenset(sources))
    dist = _DISTANCES.get(key)
    if dist is not None:
        return dist

    width, height = walls.shape
    dist = np.full((width, height), UNREACHABLE, dtype=np.int16)
    for s in sources:
        dist[s] = 0
    queue = deque(sources)
    while queue:
        x, y = queue.popleft()
        d = dist[x, y] + 1
        for dx, dy in ACTION_VECTORS:
            nx, ny = x + dx, y + dy
            if (0 <= nx < width and 0 <= ny < height
                    and not walls[nx, ny] and dist[nx, ny] == UNREACHABLE):
                dist[nx, ny] = d
                queue.append((nx, ny))
    return _DISTANCES.put(key, dist)


def open_moves(walls, x, y):
    """Indices of the moves from (x, y) that do not hit a wall.

    Cells outside the maze count as walls, so mazes without an outer
    wall are handled too.
    """
    width, height = walls.shape
    return [i for i, (dx, dy) in enumerate(ACTION_VECTORS)
            if 0 <= x + dx < width and 0 <= y + dy < height
            and not walls[x + dx, y + dy]]


def _ghost_moves(walls, x, y, heading):
    """Legal ghost moves: never stop, never turn around unless forced."""
    moves = open_moves(walls, x, y)
    if heading >= 0 and len(moves) > 1:
        moves = [i for i in moves if i != REVERSE_INDEX[heading]]
    return moves


def ghost_reach_times(walls, walls_key, source, heading):
    """Return the number of moves a ghost needs to reach every cell.

    Unlike ``bfs_distances``, this respects the ghost movement rules:
    a ghost never stops and never turns around, unless it is in a dead
    end. A ghost right behind Pacman but heading away from him is thus
    not an immediate threat, while plain BFS says it is one step away.
    The search runs on (cell, heading) pairs.

    Arguments:
        walls: boolean numpy array of shape (width, height).
        walls_key: hashable key identifying the maze (for the cache).
        source: (x, y) cell of the ghost.
        heading: index in ``ACTIONS`` of the ghost direction, or -1 if
            the ghost has no direction yet (it may then go anywhere).

    Returns:
        An int16 numpy array of shape (width, height); walls and
        unreachable cells hold ``UNREACHABLE``.
    """
    key = ("ghost", walls_key, source, heading)
    times = _DISTANCES.get(key)
    if times is not None:
        return times

    width, height = walls.shape
    seen = np.zeros((width, height, N_ACTIONS), dtype=bool)
    times = np.full((width, height), UNREACHABLE, dtype=np.int16)
    times[source] = 0
    queue = deque([(source[0], source[1], heading, 0)])
    while queue:
        x, y, last, t = queue.popleft()
        for i in _ghost_moves(walls, x, y, last):
            nx, ny = x + ACTION_VECTORS[i][0], y + ACTION_VECTORS[i][1]
            if not seen[nx, ny, i]:
                seen[nx, ny, i] = True
                times[nx, ny] = min(times[nx, ny], t + 1)
                queue.append((nx, ny, i, t + 1))
    return _DISTANCES.put(key, times)


def greedy_ghost_step(walls, ghost, heading, target):
    """Predict the next cell of a ghost, assuming it is greedy.

    Mirrors ``GreedyGhost``: among its legal moves, the ghost takes the
    first one that minimises the Manhattan distance to Pacman. The game
    state does not say which kind of ghost is playing, so this model is
    used for every ghost; for a ``SmartyGhost`` (which plans with A*) it
    is only an approximation, and the lookahead features, which assume
    a worst-case ghost, cover that case.
    """
    x, y = ghost
    moves = _ghost_moves(walls, x, y, heading)
    if not moves:
        return ghost
    cells = [(x + ACTION_VECTORS[i][0], y + ACTION_VECTORS[i][1])
             for i in moves]
    return min(cells, key=lambda c: abs(c[0] - target[0])
               + abs(c[1] - target[1]))


class Lookahead:
    """Small adversarial search used to build "lookahead" features.

    Pacman maximises and every ghost minimises the game score: -1 per
    move, +10 per food, +500 for eating the last food and -500 when a
    ghost catches Pacman. Ghosts follow the real game rules (no stop,
    no U-turn unless forced). At the search horizon a state is scored by
    ``score - FOOD_WEIGHT * maze distance to the nearest food``, so that
    moving towards food breaks ties between equal scores.

    The expert's moves are very consistent with such a 3-move search
    (``expert_analysis`` in train.py). The values of the four moves are
    given to the network as features; the network still learns how to
    use them, how to break ties and when to trust other features.

    Alpha-beta pruning is used, with a fresh window for every root move,
    so the returned value of each move is exact.
    """

    FOOD_WEIGHT = 0.25
    DEATH = -500
    WIN = 500
    FOOD = 10

    def __init__(self, walls, walls_key):
        """Precompute the open neighbours of every free cell."""
        self.walls = walls
        self.walls_key = walls_key
        width, height = walls.shape
        self.neighbours = {}
        for x in range(width):
            for y in range(height):
                if not walls[x, y]:
                    self.neighbours[(x, y)] = [
                        (i, (x + ACTION_VECTORS[i][0],
                             y + ACTION_VECTORS[i][1]))
                        for i in open_moves(walls, x, y)]

    def _food_distance(self, cell, food):
        """Maze distance from ``cell`` to the nearest cell of ``food``."""
        if not food:
            return 0
        dist = bfs_distances(self.walls, self.walls_key, food)
        return int(dist[cell])

    def _ghost_moves(self, ghost):
        """(heading, cell) pairs a ghost (x, y, heading) can move to."""
        x, y, heading = ghost
        moves = self.neighbours[(x, y)]
        if heading >= 0 and len(moves) > 1:
            moves = [m for m in moves if m[0] != REVERSE_INDEX[heading]]
        return moves

    def _pacman_turn(self, pacman, ghosts, food, score, depth, alpha, beta):
        """Max node: Pacman picks the move with the highest value."""
        if depth == 0:
            return score - self.FOOD_WEIGHT * self._food_distance(
                pacman, food)
        value = -float("inf")
        for _, cell in self.neighbours[pacman]:
            value = max(value, self._pacman_move(
                cell, ghosts, food, score, depth, alpha, beta))
            if value >= beta:
                return value
            alpha = max(alpha, value)
        return value

    def _pacman_move(self, cell, ghosts, food, score, depth, alpha, beta):
        """Apply a Pacman move (time penalty, death, food) then ghosts."""
        score -= 1
        if any((g[0], g[1]) == cell for g in ghosts):
            return score + self.DEATH
        if cell in food:
            food = food - {cell}
            score += self.FOOD
            if not food:
                return score + self.WIN
        return self._ghost_turn(cell, ghosts, 0, (), food, score, depth,
                                alpha, beta)

    def _ghost_turn(self, pacman, ghosts, index, moved, food, score, depth,
                    alpha, beta):
        """Min node: ghost ``index`` moves, then the next ghost."""
        if index == len(ghosts):
            return self._pacman_turn(pacman, moved, food, score, depth - 1,
                                     alpha, beta)
        value = float("inf")
        for heading, cell in self._ghost_moves(ghosts[index]):
            if cell == pacman:
                child = score + self.DEATH
            else:
                child = self._ghost_turn(
                    pacman, ghosts, index + 1,
                    moved + ((cell[0], cell[1], heading),), food, score,
                    depth, alpha, beta)
            value = min(value, child)
            if value <= alpha:
                return value
            beta = min(beta, value)
        return value

    def values(self, pacman, ghosts, food, depth):
        """Exact minimax value of each move (None for illegal moves).

        Arguments:
            pacman: (x, y) cell of Pacman.
            ghosts: list of (x, y, heading index) tuples.
            food: frozenset of food cells.
            depth: number of Pacman moves searched.
        """
        values = [None] * N_ACTIONS
        for i, cell in self.neighbours[pacman]:
            values[i] = self._pacman_move(
                cell, tuple(ghosts), food, 0, depth,
                -float("inf"), float("inf"))
        return values


def _search_features(values):
    """Turn the minimax values of the moves into features.

    For each move: minus its regret (the gap to the best move, in units
    of one food, floored at -3, so 0 for a best move), whether it is a
    best move, whether it is the first best move in the
    North/South/East/West order, and whether it surely loses or wins
    within the horizon. Columns are written through the ``*_OFFSET``
    constants, so the agent's veto reads the same column.
    """
    feats = np.zeros((N_ACTIONS, N_SEARCH_FEATURES), dtype=np.float32)
    legal = [v for v in values if v is not None]
    if not legal:
        return feats
    best = max(legal)
    first_found = False
    for i, v in enumerate(values):
        if v is None:
            continue
        is_best = abs(v - best) < 1e-6
        feats[i, REGRET_OFFSET] = max((v - best) / Lookahead.FOOD, -3.0)
        feats[i, IS_BEST_OFFSET] = float(is_best)
        feats[i, FIRST_BEST_OFFSET] = float(is_best and not first_found)
        feats[i, LOSES_OFFSET] = float(v < Lookahead.DEATH / 2)
        feats[i, WINS_OFFSET] = float(v > Lookahead.WIN / 2)
        first_found = first_found or is_best
    return feats


def _scaled(dist):
    """Map a distance to [0, 2]; walls and unreachable cells map to 2."""
    return np.minimum(dist, 2 * DIST_SCALE) / DIST_SCALE


def _window(array, origin, fill=0.0):
    """Cut the GRID_W x GRID_H window starting at ``origin``.

    Cells outside the maze are set to ``fill`` (1 for the wall channel,
    so that padding looks like walls).
    """
    out = np.full((GRID_W, GRID_H), fill, dtype=np.float32)
    part = array[origin[0]:origin[0] + GRID_W,
                 origin[1]:origin[1] + GRID_H]
    out[:part.shape[0], :part.shape[1]] = part
    return out


def _window_origin(shape, pacman):
    """Window origin keeping Pacman inside it (0 for mazes that fit)."""
    return tuple(
        int(np.clip(p - g // 2, 0, max(s - g, 0)))
        for s, g, p in zip(shape, (GRID_W, GRID_H), pacman))


def _hand_features(walls, walls_key, food, food_cells, ghosts, headings,
                   ghost_field, ghost_times, time_field, pacman,
                   direction, food_dist_now, ghost_dist_now):
    """Hand-made features of each move (N_ACTIONS x N_HAND_FEATURES).

    * Food: does the move eat, how close does it bring Pacman to food,
      how much food lies nearby (fraction of the remaining food within
      3 and within 8 steps, and the mean of 1 / (distance + 1) over the
      food, which favours big clusters).
    * Ghost danger with maze distances: distance from the nearest and
      the farthest ghost to the new cell (ghosts move right after
      Pacman: 0 means walking into a ghost, 1 means a ghost can catch
      Pacman on its turn), and the Manhattan distance for comparison.
    * Escape room: the "Voronoi" area of cells Pacman reaches strictly
      before any ghost, the food in it and the nearest such food. A dead
      end next to a ghost has a tiny area.
    * The same ghost features with direction-aware reach times (ghosts
      cannot turn around), and the predicted step of a greedy ghost.
    * The move itself: number of exits of the new cell, U-turn, going
      straight on.
    """
    feats = np.zeros((N_ACTIONS, N_HAND_FEATURES), dtype=np.float32)
    n_food = max(len(food_cells), 1)
    free = max(int((~walls).sum()), 1)
    reverse = Directions.REVERSE.get(direction, Directions.STOP)
    food_idx = tuple(np.array(food_cells, dtype=int).reshape(-1, 2).T)

    for i in open_moves(walls, *pacman):
        nx, ny = pacman[0] + ACTION_VECTORS[i][0], \
            pacman[1] + ACTION_VECTORS[i][1]
        new = (nx, ny)
        dist = bfs_distances(walls, walls_key, (new,)).astype(np.int32)

        # Food.
        food_d = dist[food_idx]
        nearest = int(food_d.min()) if food_cells else 0

        # Ghost danger, maze distances.
        g_to_new = sorted(
            int(bfs_distances(walls, walls_key, (g,))[new]) for g in ghosts)
        g_min = g_to_new[0] if ghosts else UNREACHABLE
        g_max = g_to_new[-1] if ghosts else UNREACHABLE
        manhattan = min((abs(nx - gx) + abs(ny - gy) for gx, gy in ghosts),
                        default=UNREACHABLE)

        # Escape room against the maze-distance ghost field.
        safe = dist < ghost_field
        safe_food_d = dist[safe & food]

        # Same, with direction-aware ghost reach times.
        t_to_new = sorted(int(t[new]) for t in ghost_times)
        t_min = t_to_new[0] if ghosts else UNREACHABLE
        t_max = t_to_new[-1] if ghosts else UNREACHABLE
        safe_t = dist < time_field
        safe_t_food_d = dist[safe_t & food]

        # Where would greedy ghosts go after this move?
        steps = [greedy_ghost_step(walls, g, h, new)
                 for g, h in zip(ghosts, headings)]
        after = min((int(bfs_distances(walls, walls_key, (c,))[new])
                     for c in steps), default=UNREACHABLE)

        feats[i] = [
            float(food[nx, ny]),                    # eats a food
            _scaled(nearest),
            float(np.clip(nearest - food_dist_now, -1, 1)),
            (food_d <= 3).sum() / n_food,
            (food_d <= 8).sum() / n_food,
            (1.0 / (food_d + 1.0)).sum() / n_food,  # in [0, 1]
            _scaled(g_min),
            _scaled(g_max),
            float(g_min == 0),                      # walks into a ghost
            float(g_min <= 1),                      # ghost can catch next
            _scaled(manhattan),                     # Manhattan, not maze
            float(np.clip(g_min - ghost_dist_now, -1, 1)),
            safe.sum() / free,
            (safe & food).sum() / n_food,
            _scaled(safe_food_d.min() if safe_food_d.size else UNREACHABLE),
            _scaled(t_min),
            _scaled(t_max),
            float(t_min <= 1),                      # a ghost can get there
            safe_t.sum() / free,
            (safe_t & food).sum() / n_food,
            _scaled(safe_t_food_d.min() if safe_t_food_d.size
                    else UNREACHABLE),
            float(any(c == new for c in steps)),    # greedy ghost lands
            _scaled(after),
            len(open_moves(walls, nx, ny)) / 4.0,  # exits of new cell
            float(ACTIONS[i] == reverse),           # U-turn
            float(ACTIONS[i] == direction),         # goes straight on
        ]
    return feats


def state_to_tensor(state, with_grid=False):
    """Build the input of the network from a GameState.

    Arguments:
        state: a GameState object
        with_grid: also append the maze channels (CNN ablation only).

    Returns:
        A float tensor: the per-move features and the global features
        (``INPUT_SIZE`` values), then the maze channels if ``with_grid``
        (``GRID_INPUT_SIZE`` values in total). See ``split_input``.
    """
    walls = np.array(state.getWalls().data, dtype=bool)
    walls_key = walls.tobytes()
    food = np.array(state.getFood().data, dtype=bool)
    food_cells = tuple(zip(*(c.tolist() for c in np.nonzero(food))))

    pacman = tuple(int(c) for c in state.getPacmanPosition())
    ghosts = [tuple(int(c) for c in g) for g in state.getGhostPositions()]
    headings = [ACTION_TO_INDEX.get(d, -1)
                for d in state.getGhostDirections()]
    direction = state.getPacmanState().configuration.direction

    # Distance fields (all UNREACHABLE when there is no ghost).
    nothing = np.full(walls.shape, UNREACHABLE, dtype=np.int16)
    pac_dist = bfs_distances(walls, walls_key, (pacman,))
    ghost_field = np.minimum.reduce(
        [nothing] + [bfs_distances(walls, walls_key, (g,)) for g in ghosts])
    ghost_times = [ghost_reach_times(walls, walls_key, g, h)
                   for g, h in zip(ghosts, headings)]
    time_field = np.minimum.reduce([nothing] + ghost_times)

    food_dist_now = int(
        bfs_distances(walls, walls_key, food_cells)[pacman]) \
        if food_cells else 0
    ghost_dist_now = int(ghost_field[pacman])

    # 1. Per-move features: legal mask, hand-made, lookahead.
    legal = np.zeros((N_ACTIONS, 1), dtype=np.float32)
    legal[open_moves(walls, *pacman)] = 1.0
    hand = _hand_features(
        walls, walls_key, food, food_cells, ghosts, headings, ghost_field,
        ghost_times, time_field, pacman, direction, food_dist_now,
        ghost_dist_now)
    search = _LOOKAHEADS.get(walls_key)
    if search is None:
        search = _LOOKAHEADS.put(walls_key, Lookahead(walls, walls_key))
    ghost_tuples = [g + (h,) for g, h in zip(ghosts, headings)]
    search_feats = [
        _search_features(search.values(pacman, ghost_tuples,
                                       frozenset(food_cells), d))
        for d in SEARCH_DEPTHS]
    actions = np.concatenate([legal, hand] + search_feats, axis=1)
    deepest = search_feats[-1]

    # 2. Global features (hand-made, then lookahead).
    glob = np.array([
        len(ghosts) / 2.0,
        len(food_cells) / 10.0,
        _scaled(food_dist_now),
        _scaled(ghost_dist_now),
        float(ghost_dist_now <= 2),
        legal.sum() / 4.0,
        _scaled(int(time_field[pacman])),
        float(time_field[pacman] <= 2),
        deepest[:, IS_BEST_OFFSET].sum() / 4.0,     # number of best moves
        float(deepest[:, LOSES_OFFSET].sum() == legal.sum()),  # all lose
    ], dtype=np.float32)

    blocks = [actions.ravel(), glob]
    if with_grid:
        blocks.append(_maze_channels(
            walls, food, pacman, ghosts, headings, pac_dist, ghost_field,
            time_field).ravel())
    return torch.from_numpy(np.concatenate(blocks).astype(np.float32))


def _maze_channels(walls, food, pacman, ghosts, headings, pac_dist,
                   ghost_field, time_field):
    """Maze channels (N_CHANNELS x GRID_W x GRID_H) for the CNN branch."""
    pac_map = np.zeros(walls.shape, dtype=np.float32)
    pac_map[pacman] = 1.0
    ghost_map = np.zeros(walls.shape, dtype=np.float32)
    heading_maps = np.zeros((N_ACTIONS,) + walls.shape, dtype=np.float32)
    for g, h in zip(ghosts, headings):
        ghost_map[g] += 1.0
        if h >= 0:
            heading_maps[h][g] += 1.0
    origin = _window_origin(walls.shape, pacman)
    return np.stack([
        _window(walls.astype(np.float32), origin, fill=1.0),
        _window(food.astype(np.float32), origin),
        _window(pac_map, origin),
        _window(ghost_map, origin),
        _window(_scaled(pac_dist), origin, fill=2.0),
        _window(_scaled(ghost_field), origin, fill=2.0),
        _window(_scaled(time_field), origin, fill=2.0),
    ] + [_window(m, origin) for m in heading_maps])


def split_input(x):
    """Split a batch of flat inputs into its blocks.

    Returns:
        acts: (B, N_ACTIONS, N_ACTION_FEATURES) per-move features,
        glob: (B, N_GLOBAL_FEATURES) global features,
        grid: (B, N_CHANNELS, GRID_W, GRID_H) maze channels, or None
            when the inputs were built without them.
    """
    acts = x[:, :ACTION_SIZE].reshape(-1, N_ACTIONS, N_ACTION_FEATURES)
    glob = x[:, ACTION_SIZE:INPUT_SIZE]
    grid = None
    if x.shape[1] == GRID_INPUT_SIZE:
        grid = x[:, INPUT_SIZE:].reshape(-1, N_CHANNELS, GRID_W, GRID_H)
    return acts, glob, grid


def legal_mask(x):
    """(B, N_ACTIONS) boolean mask of the legal moves of a batch."""
    return split_input(x)[0][:, :, 0] > 0.5


class PacmanDataset(Dataset):
    """Expert (state, move) pairs turned into tensors.

    Attributes:
        inputs: (N, INPUT_SIZE) float tensor (see ``state_to_tensor``),
            or (N, GRID_INPUT_SIZE) with the maze channels.
        actions: (N,) long tensor of move indices in ``ACTIONS`` order.
        groups: (N,) long tensor, the maze id of every sample, used to
            validate on mazes never seen during training (as on the
            leaderboard test set).
    """

    def __init__(self, path, with_grid=False):
        """
        Load and transform the pickled dataset into a format suitable
        for training your architecture.

        Arguments:
            path: The file path to the pickled dataset.
            with_grid: also build the maze channels (CNN ablation).
        """
        # The pickle is the course-provided dataset (trusted source).
        with open(path, "rb") as f:
            data = pickle.load(f)

        maze_ids = {}
        inputs, actions, groups = [], [], []
        for s, a in data:
            inputs.append(state_to_tensor(s, with_grid))
            actions.append(ACTION_TO_INDEX[a])
            key = np.array(s.getWalls().data, dtype=bool).tobytes()
            groups.append(maze_ids.setdefault(key, len(maze_ids)))

        self.inputs = torch.stack(inputs)
        self.actions = torch.tensor(actions, dtype=torch.long)
        self.groups = torch.tensor(groups, dtype=torch.long)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.actions[idx]
