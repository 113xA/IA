"""State encoding and dataset.

A GameState becomes an image of the maze centred on Pacman (egocentric
view). Only observed information is encoded: walls, food, ghosts and
the direction each ghost is moving in.
"""

import pickle

import numpy as np
import torch
from torch.utils.data import Dataset

from pacman_module.game import Directions

# Order of the network outputs.
ACTIONS = [Directions.NORTH, Directions.SOUTH,
           Directions.EAST, Directions.WEST]
ACTION_TO_INDEX = {a: i for i, a in enumerate(ACTIONS)}

# Every maze is 20 x 10. A 39 x 19 window centred on Pacman always
# contains the whole maze, wherever Pacman is.
MAZE_W, MAZE_H = 20, 10
VIEW_W, VIEW_H = 2 * MAZE_W - 1, 2 * MAZE_H - 1
CENTER = (MAZE_W - 1, MAZE_H - 1)
# Cells next to Pacman, in ACTIONS order (the y axis points up).
NEIGHBOURS = [(CENTER[0], CENTER[1] + 1), (CENTER[0], CENTER[1] - 1),
              (CENTER[0] + 1, CENTER[1]), (CENTER[0] - 1, CENTER[1])]

# Channels: walls, food, ghosts, then one per ghost heading (N, S, E, W).
WALL, FOOD, GHOST, GHOST_HEADING = 0, 1, 2, 3
N_CHANNELS = GHOST_HEADING + len(ACTIONS)


def state_to_tensor(state):
    """
    Build the input of the network: the egocentric view.

    Returns:
        A (N_CHANNELS, VIEW_W, VIEW_H) float tensor of 0/1 values.
        Cells outside the maze are walls.

    Arguments:
        state: a GameState object (maze of at most MAZE_W x MAZE_H)
    """
    walls = np.array(state.getWalls().data, dtype=bool)
    food = np.array(state.getFood().data, dtype=bool)
    width, height = walls.shape
    px, py = state.getPacmanPosition()
    # Shift that moves Pacman's cell to the centre of the view.
    dx, dy = CENTER[0] - px, CENTER[1] - py

    view = np.zeros((N_CHANNELS, VIEW_W, VIEW_H), dtype=np.float32)
    view[WALL] = 1.0
    view[WALL, dx:dx + width, dy:dy + height] = walls
    view[FOOD, dx:dx + width, dy:dy + height] = food

    for (gx, gy), heading in zip(state.getGhostPositions(),
                                 state.getGhostDirections()):
        x, y = int(gx) + dx, int(gy) + dy
        view[GHOST, x, y] = 1.0
        if heading in ACTION_TO_INDEX:  # "Stop" at the start of a game
            view[GHOST_HEADING + ACTION_TO_INDEX[heading], x, y] = 1.0

    return torch.from_numpy(view)


# Left-right mirror: East and West swap, in the ghost-heading channels
# (5 <-> 6) and in the move order (2 <-> 3).
MIRROR_CHANNELS = [0, 1, 2, 3, 4, 6, 5]
MIRROR_ACTIONS = torch.tensor([0, 1, 3, 2])


def mirror(x):
    """Left-right mirror of a batch of views (B, C, W, H). Moves follow
    with MIRROR_ACTIONS (labels: MIRROR_ACTIONS[y], outputs:
    out[:, MIRROR_ACTIONS])."""
    return x.flip(2)[:, MIRROR_CHANNELS]


def legal_mask(x):
    """(B, 4) boolean mask: True where the neighbouring cell is no wall."""
    return torch.stack([x[:, WALL, i, j] < 0.5 for i, j in NEIGHBOURS],
                       dim=1)


class PacmanDataset(Dataset):
    def __init__(self, path):
        """
        Load and transform the pickled dataset into a format suitable
        for training your architecture.

        Arguments:
            path: The file path to the pickled dataset.
        """
        with open(path, "rb") as f:
            data = pickle.load(f)

        maze_ids = {}
        inputs, actions, groups = [], [], []
        for s, a in data:
            inputs.append(state_to_tensor(s))
            actions.append(ACTION_TO_INDEX[a])
            # Maze id (same walls = same maze), for the validation split.
            maze = np.array(s.getWalls().data, dtype=bool).tobytes()
            groups.append(maze_ids.setdefault(maze, len(maze_ids)))

        # 0/1 values: uint8 takes 4x less memory than float32.
        self.inputs = torch.stack(inputs).to(torch.uint8)
        self.actions = torch.tensor(actions)
        self.groups = torch.tensor(groups)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx].float(), self.actions[idx]
