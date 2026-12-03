"""Dataset handling and feature engineering for imitation learning.

A GameState is turned into one flat float tensor made of three parts:

1. Spatial channels (``N_CHANNELS`` x ``GRID_W`` x ``GRID_H``): walls,
   food, Pacman, ghosts and two maze-distance fields. They feed the
   convolutional branch of the network.
2. Per-action features (``N_ACTIONS`` x ``N_ACTION_FEATURES``): for each
   move, what Pacman would gain (food) and risk (ghosts) by taking it.
   Every distance is a true maze distance (BFS), not a Manhattan one,
   because walls make Manhattan distances misleading.
3. Global features (``N_GLOBAL_FEATURES``) about the whole state.

The legal-action mask is the first per-action feature, so the network
and the agent can both rule out illegal moves.

The expert never stops (no ``Stop`` in the dataset), so only the four
moves are modelled.
"""

import pickle
from collections import deque

import numpy as np
import torch
from torch.utils.data import Dataset

from pacman_module.game import Directions

# Fixed action order shared by the dataset, the network and the agent.
ACTIONS = [Directions.NORTH, Directions.SOUTH,
           Directions.EAST, Directions.WEST]
ACTION_TO_INDEX = {a: i for i, a in enumerate(ACTIONS)}
ACTION_VECTORS = [(0, 1), (0, -1), (1, 0), (-1, 0)]
REVERSE_INDEX = [1, 0, 3, 2]
N_ACTIONS = len(ACTIONS)

# Every maze of the dataset and of the test set is 20 x 10.
GRID_W = 20
GRID_H = 10
# Channels: walls, food, Pacman, ghosts, Pacman distance, ghost distance,
# ghost reach time (direction aware), then one ghost-heading map per
# direction (North, South, East, West).
N_CHANNELS = 11
HEADING_CHANNELS = [7, 8, 9, 10]

# Depths of the adversarial lookahead searches (see ``Lookahead``).
SEARCH_DEPTHS = (1, 2, 3)

N_BASE_ACTION_FEATURES = 32
N_ACTION_FEATURES = N_BASE_ACTION_FEATURES + 5 * len(SEARCH_DEPTHS)
N_GLOBAL_FEATURES = 10

GRID_SIZE = N_CHANNELS * GRID_W * GRID_H
ACTION_SIZE = N_ACTIONS * N_ACTION_FEATURES
INPUT_SIZE = GRID_SIZE + ACTION_SIZE + N_GLOBAL_FEATURES

# Scale for maze distances, and value used for unreachable cells.
DIST_SCALE = 30.0
UNREACHABLE = 999

# BFS results are cached per (maze, source cell): states of one game share
# their maze, so most distance maps are computed only once.
_BFS_CACHE = {}
_BFS_CACHE_MAX = 200000
# One ``Lookahead`` search object per maze.
_LOOKAHEADS = {}


def bfs_distances(walls, walls_key, source):
    """Return maze distances from ``source`` to every cell.

    Arguments:
        walls: boolean numpy array of shape (width, height).
        walls_key: hashable key identifying the maze (for the cache).
        source: (x, y) start cell.

    Returns:
        An int numpy array of shape (width, height); walls and
        unreachable cells hold ``UNREACHABLE``.
    """
    key = (walls_key, source)
    cached = _BFS_CACHE.get(key)
    if cached is not None:
        return cached

    width, height = walls.shape
    dist = np.full((width, height), UNREACHABLE, dtype=np.int32)
    dist[source] = 0
    queue = deque([source])
    while queue:
        x, y = queue.popleft()
        d = dist[x, y] + 1
        for dx, dy in ACTION_VECTORS:
            nx, ny = x + dx, y + dy
            if (0 <= nx < width and 0 <= ny < height
                    and not walls[nx, ny] and dist[nx, ny] == UNREACHABLE):
                dist[nx, ny] = d
                queue.append((nx, ny))

    if len(_BFS_CACHE) > _BFS_CACHE_MAX:
        _BFS_CACHE.clear()
    _BFS_CACHE[key] = dist
    return dist


def _ghost_moves(walls, x, y, heading):
    """Legal ghost moves: never stop, never turn around unless forced."""
    moves = [i for i, (dx, dy) in enumerate(ACTION_VECTORS)
             if not walls[x + dx, y + dy]]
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
        An int numpy array of shape (width, height); walls and
        unreachable cells hold ``UNREACHABLE``.
    """
    key = ("ghost", walls_key, source, heading)
    cached = _BFS_CACHE.get(key)
    if cached is not None:
        return cached

    width, height = walls.shape
    seen = np.zeros((width, height, N_ACTIONS), dtype=bool)
    times = np.full((width, height), UNREACHABLE, dtype=np.int32)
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

    if len(_BFS_CACHE) > _BFS_CACHE_MAX:
        _BFS_CACHE.clear()
    _BFS_CACHE[key] = times
    return times


def greedy_ghost_step(walls, ghost, heading, target):
    """Predict the next cell of a greedy ghost chasing ``target``.

    Mirrors ``GreedyGhost``: among its legal moves, the ghost takes the
    first one that minimises the Manhattan distance to Pacman.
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

    Data analysis showed that the expert's moves are very consistent
    with such a 3-move search. The values of the four moves are given to
    the network as features; the network still has to learn how to use
    them (and how to break ties between equally valued moves).

    Alpha-beta pruning is used, with a fresh window for every root move,
    so the returned value of each move is exact.
    """

    FOOD_WEIGHT = 0.25
    DEATH = -500
    WIN = 500
    FOOD = 10

    def __init__(self, walls, walls_key):
        self.walls = walls
        self.walls_key = walls_key
        width, height = walls.shape
        self.neighbours = {}
        for x in range(1, width - 1):
            for y in range(1, height - 1):
                if not walls[x, y]:
                    self.neighbours[(x, y)] = [
                        (i, (x + dx, y + dy))
                        for i, (dx, dy) in enumerate(ACTION_VECTORS)
                        if not walls[x + dx, y + dy]]

    def _food_distance(self, cell, food):
        """Maze distance from ``cell`` to the nearest food of ``food``."""
        if not food:
            return 0
        key = ("food", self.walls_key, food)
        dist = _BFS_CACHE.get(key)
        if dist is None:
            # Multi-source BFS from every food cell.
            dist = {f: 0 for f in food}
            queue = deque(food)
            while queue:
                c = queue.popleft()
                for _, n in self.neighbours[c]:
                    if n not in dist:
                        dist[n] = dist[c] + 1
                        queue.append(n)
            if len(_BFS_CACHE) > _BFS_CACHE_MAX:
                _BFS_CACHE.clear()
            _BFS_CACHE[key] = dist
        return dist.get(cell, UNREACHABLE)

    def _ghost_moves(self, ghost):
        x, y, heading = ghost
        moves = self.neighbours[(x, y)]
        if heading >= 0 and len(moves) > 1:
            moves = [m for m in moves if m[0] != REVERSE_INDEX[heading]]
        return moves

    def _pacman_turn(self, pacman, ghosts, food, score, depth, alpha, beta):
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
        values: list = [None] * N_ACTIONS
        for i, cell in self.neighbours[pacman]:
            values[i] = self._pacman_move(
                cell, tuple(ghosts), food, 0, depth,
                -float("inf"), float("inf"))
        return values


def _search_features(values):
    """Turn the minimax values of the moves into features.

    For each move: its regret (gap to the best move, in units of one
    food), whether it is a best move, whether it is the first best move
    in the North/South/East/West order, and whether it surely loses or
    wins within the horizon.
    """
    legal = [v for v in values if v is not None]
    best = max(legal)
    feats = np.zeros((N_ACTIONS, 5), dtype=np.float32)
    first_found = False
    for i, v in enumerate(values):
        if v is None:
            continue
        is_best = abs(v - best) < 1e-6
        feats[i] = [
            max((v - best) / Lookahead.FOOD, -3.0),
            float(is_best),
            float(is_best and not first_found),
            float(v < Lookahead.DEATH / 2),
            float(v > Lookahead.WIN / 2),
        ]
        first_found = first_found or is_best
    return feats


def _scaled(dist):
    """Map a distance to [0, 2]; unreachable cells map to 2."""
    return np.minimum(dist, 2 * DIST_SCALE) / DIST_SCALE


def _fit(array):
    """Crop or zero-pad a (width, height) array to the fixed grid size."""
    out = np.zeros((GRID_W, GRID_H), dtype=np.float32)
    w = min(GRID_W, array.shape[0])
    h = min(GRID_H, array.shape[1])
    out[:w, :h] = array[:w, :h]
    return out


def _action_features(walls, walls_key, food, food_idx, ghosts, headings,
                     ghost_dists, ghost_field, ghost_times, time_field,
                     pacman, direction, food_dist_now, ghost_dist_now):
    """Build the per-action feature matrix (N_ACTIONS x N_ACTION_FEATURES).

    Food side: does the move eat, how close does it bring Pacman to food,
    and how much food lies nearby. Ghost side: how far are the ghosts from
    the new cell (the ghosts move right after Pacman, so 0 means death and
    1 means a ghost can catch Pacman next turn), and how much of the maze
    Pacman still reaches before any ghost (a "Voronoi" safe area, which is
    small in dead ends). The ghost side is computed twice: with plain
    maze distances and with direction-aware ghost reach times (ghosts
    cannot turn around), plus the predicted move of a greedy ghost. The
    last features describe the move itself.
    """
    width, height = walls.shape
    feats = np.zeros((N_ACTIONS, N_BASE_ACTION_FEATURES), dtype=np.float32)
    n_food = max(int(food.sum()), 1)
    free = max(int((~walls).sum()), 1)
    reverse = Directions.REVERSE.get(direction, Directions.STOP)

    for i, (dx, dy) in enumerate(ACTION_VECTORS):
        nx, ny = pacman[0] + dx, pacman[1] + dy
        if not (0 <= nx < width and 0 <= ny < height) or walls[nx, ny]:
            continue
        new = (nx, ny)
        dist = bfs_distances(walls, walls_key, new)

        # Food after the move.
        if food_idx[0].size:
            food_d = dist[food_idx]
            nearest = int(food_d.min())
        else:
            food_d = np.zeros(0)
            nearest = 0
        eats = float(food[nx, ny])

        # Ghosts after the move.
        g_to_new = sorted(int(gd[nx, ny]) for gd in ghost_dists)
        g_min = g_to_new[0]
        g_max = g_to_new[-1]
        manhattan = min(abs(nx - gx) + abs(ny - gy) for gx, gy in ghosts)

        # Cells (and food) Pacman reaches strictly before every ghost.
        safe = dist < ghost_field
        safe_area = safe.sum() / free
        safe_food = (safe & food).sum()
        safe_food_d = dist[safe & food]
        nearest_safe = int(safe_food_d.min()) if safe_food_d.size else (
            UNREACHABLE)

        # Same, with direction-aware ghost reach times.
        t_to_new = sorted(int(gt[nx, ny]) for gt in ghost_times)
        t_min = t_to_new[0]
        t_max = t_to_new[-1]
        safe_t = dist < time_field
        safe_t_food_d = dist[safe_t & food]
        nearest_safe_t = int(safe_t_food_d.min()) if safe_t_food_d.size \
            else UNREACHABLE

        # Where would greedy ghosts go after this move?
        steps = [greedy_ghost_step(walls, g, h, new)
                 for g, h in zip(ghosts, headings)]
        caught = float(any(c == new for c in steps))
        after = min(int(bfs_distances(walls, walls_key, c)[nx, ny])
                    for c in steps)

        degree = sum(
            1 for ddx, ddy in ACTION_VECTORS
            if not walls[nx + ddx, ny + ddy])

        feats[i] = [
            1.0,                                    # legal
            eats,
            _scaled(nearest),
            float(np.clip(nearest - food_dist_now, -1, 1)),
            (food_d <= 3).sum() / n_food,
            (food_d <= 8).sum() / n_food,
            (1.0 / (food_d + 1.0)).sum() if food_d.size else 0.0,
            _scaled(g_min),
            _scaled(g_max),
            1.0 / (g_min + 1.0),
            float(g_min == 0),                      # walks into a ghost
            float(g_min <= 1),                      # ghost can catch next
            float(g_min <= 2),
            manhattan / DIST_SCALE,
            float(np.clip(g_min - ghost_dist_now, -1, 1)),
            safe_area,
            safe_food / n_food,
            _scaled(nearest_safe),
            degree / 4.0,
            float(ACTIONS[i] == reverse),
            float(ACTIONS[i] == direction),         # keeps going straight
            _scaled(t_min),
            _scaled(t_max),
            1.0 / (t_min + 1.0),
            float(t_min <= 1),                      # a ghost can get there
            float(t_min <= 2),
            safe_t.sum() / free,
            (safe_t & food).sum() / n_food,
            _scaled(nearest_safe_t),
            caught,                                 # greedy ghost lands on it
            _scaled(after),
            1.0 / (after + 1.0),
        ]
    return feats


def state_to_tensor(state):
    """
    Build the input of your network.
    We encourage you to do some clever feature engineering here!

    Returns:
        A tensor of features representing the state

    Arguments:
        state: a GameState object
    """
    walls_grid = state.getWalls()
    walls = np.array(walls_grid.data, dtype=bool)
    walls_key = walls.tobytes()
    food = np.array(state.getFood().data, dtype=bool)
    food_idx = np.nonzero(food)
    n_food = int(food.sum())

    pacman = tuple(int(c) for c in state.getPacmanPosition())
    ghosts = [tuple(int(c) for c in g) for g in state.getGhostPositions()]
    headings = [ACTION_TO_INDEX.get(d, -1)
                for d in state.getGhostDirections()]
    direction = state.getPacmanState().configuration.direction

    pac_dist = bfs_distances(walls, walls_key, pacman)
    ghost_dists = [bfs_distances(walls, walls_key, g) for g in ghosts]
    ghost_field = np.minimum.reduce(ghost_dists)
    ghost_times = [ghost_reach_times(walls, walls_key, g, h)
                   for g, h in zip(ghosts, headings)]
    time_field = np.minimum.reduce(ghost_times)

    food_dist_now = int(pac_dist[food_idx].min()) if n_food else 0
    ghost_dist_now = int(min(gd[pacman] for gd in ghost_dists))

    # 1. Spatial channels.
    pac_map = np.zeros_like(walls, dtype=np.float32)
    pac_map[pacman] = 1.0
    ghost_map = np.zeros_like(walls, dtype=np.float32)
    heading_maps = np.zeros((N_ACTIONS,) + walls.shape, dtype=np.float32)
    for g, h in zip(ghosts, headings):
        ghost_map[g] += 1.0
        if h >= 0:
            heading_maps[h][g] += 1.0
    grid = np.stack([
        _fit(walls.astype(np.float32)),
        _fit(food.astype(np.float32)),
        _fit(pac_map),
        _fit(ghost_map),
        _fit(_scaled(pac_dist)),
        _fit(_scaled(ghost_field)),
        _fit(_scaled(time_field)),
    ] + [_fit(m) for m in heading_maps])

    # 2. Per-action features: hand-made ones, then lookahead ones.
    actions = _action_features(
        walls, walls_key, food, food_idx, ghosts, headings, ghost_dists,
        ghost_field, ghost_times, time_field, pacman, direction,
        food_dist_now, ghost_dist_now)
    search = _LOOKAHEADS.get(walls_key)
    if search is None:
        if len(_LOOKAHEADS) > 5000:
            _LOOKAHEADS.clear()
        search = _LOOKAHEADS[walls_key] = Lookahead(walls, walls_key)
    ghost_tuples = [g + (h,) for g, h in zip(ghosts, headings)]
    food_set = frozenset(zip(*(idx.tolist() for idx in food_idx)))
    search_feats = [
        _search_features(search.values(pacman, ghost_tuples, food_set, d))
        for d in SEARCH_DEPTHS]
    deepest = search_feats[-1]
    actions = np.concatenate([actions] + search_feats, axis=1)

    # 3. Global features.
    glob = np.array([
        float(len(ghosts) > 1),
        n_food / 10.0,
        _scaled(food_dist_now),
        _scaled(ghost_dist_now),
        float(ghost_dist_now <= 2),
        actions[:, 0].sum() / 4.0,
        _scaled(int(time_field[pacman])),
        float(time_field[pacman] <= 2),
        deepest[:, 1].sum() / 4.0,              # number of best moves
        float(deepest[:, 3].sum() == actions[:, 0].sum()),  # all lose
    ], dtype=np.float32)

    return torch.from_numpy(np.concatenate(
        [grid.ravel(), actions.ravel(), glob]).astype(np.float32))


def split_input(x):
    """Split a batch of flat inputs into (grid, action feats, globals)."""
    grid = x[:, :GRID_SIZE].view(-1, N_CHANNELS, GRID_W, GRID_H)
    acts = x[:, GRID_SIZE:GRID_SIZE + ACTION_SIZE].view(
        -1, N_ACTIONS, N_ACTION_FEATURES)
    glob = x[:, GRID_SIZE + ACTION_SIZE:]
    return grid, acts, glob


class PacmanDataset(Dataset):
    def __init__(self, path):
        """
        Load and transform the pickled dataset into a format suitable
        for training your architecture.

        Besides inputs and action indices, the maze of every sample is
        kept (``self.groups``) so that validation can be done on mazes
        never seen during training, as on the leaderboard test set.

        Arguments:
            path: The file path to the pickled dataset.
        """
        # The pickle is the course-provided dataset (trusted source).
        with open(path, "rb") as f:
            data = pickle.load(f)

        maze_ids = {}
        inputs, actions, groups = [], [], []
        for s, a in data:
            inputs.append(state_to_tensor(s))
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
