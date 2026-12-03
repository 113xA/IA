"""Neural network that scores Pacman's four moves.

The network reads a state as four "move tokens", one per move, and gives
each token a score (logit). Scoring moves with shared weights, instead
of mapping a state vector to four outputs, means that a feature such as
"this move walks into a ghost" is judged the same way whatever its
direction.

* Move encoder: a shared MLP encodes the per-move features (legal flag,
  hand-made food/ghost features and lookahead values, see data.py).
* Maze branch (optional, ``use_grid``): a residual CNN with dilated
  convolutions (receptive field of 23 x 23 cells) turns the maze
  channels into one embedding per cell. The embedding of the cell
  each move leads to is added to that move's token, and the pooled maze
  embedding goes into the context vector.
* Context: the global features (and the pooled maze embedding) are
  encoded once and added to every token, together with a learned
  embedding of each direction (``use_direction``), i.e. a per-direction
  bias. It was meant for the expert's North > South > East > West
  tie-breaking, but the "first best move" lookahead feature already
  encodes that order, and the ablation finds no measurable effect.
* Move mixer (optional, ``use_mixer``): self-attention over the legal
  move tokens, because a move is only good or bad compared with the
  other moves (e.g. "the only move that does not lose").
* Head: a shared MLP gives one logit per token. Illegal moves get a
  very low logit, so they are never predicted.

The optional parts exist for the ablation study run by
``python train.py --cv`` (results in train.py). They did not improve
accuracy, so the final model is the plain shared per-move MLP with
context and direction embeddings (both options off by default, about
16.5k parameters).
"""

import torch
import torch.nn as nn

from data import (ACTION_VECTORS, N_ACTION_FEATURES, N_ACTIONS,
                  N_CHANNELS, N_GLOBAL_FEATURES, PACMAN_CHANNEL,
                  legal_mask, split_input)

MASK_VALUE = -1e4


class ConvBlock(nn.Module):
    """Residual block: dilated 3x3 conv, then 3x3 conv, with BatchNorm."""

    def __init__(self, channels, dilation=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation,
                      dilation=dilation),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        """Add the block output to its input (residual connection)."""
        return self.act(x + self.body(x))


class MazeEncoder(nn.Module):
    """CNN giving one embedding per maze cell.

    The stem (3x3) and the blocks (dilations 1, 2, 4, each followed by a
    3x3 conv) give a receptive field of 1 + 2 + 4 + 6 + 10 = 23 cells:
    every cell sees the whole height of a 20 x 10 maze and more than
    half of its width; the pooled embedding adds global context.
    """

    def __init__(self, channels):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(N_CHANNELS, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[
            ConvBlock(channels, dilation=d) for d in (1, 2, 4)])
        self.register_buffer(
            "offsets", torch.tensor(ACTION_VECTORS, dtype=torch.long),
            persistent=False)

    def forward(self, grid):
        """Return the cell embeddings next to Pacman and pooled ones.

        Arguments:
            grid: (B, N_CHANNELS, GRID_W, GRID_H) maze channels.

        Returns:
            neighbours: (B, N_ACTIONS, C), embedding of the cell each
                move leads to,
            pooled: (B, 2C), mean and max over the maze.
        """
        cells = self.blocks(self.stem(grid))
        b, c, w, h = cells.shape
        # data.py always keeps Pacman inside the window, so his one-hot
        # channel gives his cell.
        flat = grid[:, PACMAN_CHANNEL].reshape(b, -1).argmax(dim=1)
        px = torch.div(flat, h, rounding_mode="floor")
        py = flat % h
        nx = (px[:, None] + self.offsets[None, :, 0]).clamp(0, w - 1)
        ny = (py[:, None] + self.offsets[None, :, 1]).clamp(0, h - 1)
        index = (nx * h + ny)[:, None, :].expand(b, c, N_ACTIONS)
        neighbours = cells.reshape(b, c, -1).gather(2, index)
        pooled = torch.cat([cells.mean(dim=(2, 3)),
                            cells.amax(dim=(2, 3))], dim=1)
        return neighbours.transpose(1, 2), pooled


class PacmanNetwork(nn.Module):
    """Move-token network: one logit per move (North, South, East, West).

    Arguments:
        use_grid: add the CNN maze branch (ablation only).
        use_mixer: add self-attention between the move tokens (ablation
            only).
        use_direction: learn the per-direction embedding (False keeps
            it at zero, for the ablation).
        conv_channels, d_model, n_heads, n_layers, dropout: sizes.
    """

    def __init__(self, use_grid=False, use_mixer=False, use_direction=True,
                 conv_channels=32, d_model=64, n_heads=4, n_layers=2,
                 dropout=0.1):
        super().__init__()
        self.use_grid = use_grid
        self.use_mixer = use_mixer

        self.move_encoder = nn.Sequential(
            nn.Linear(N_ACTION_FEATURES, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        context_size = N_GLOBAL_FEATURES
        if use_grid:
            self.maze = MazeEncoder(conv_channels)
            self.cell_proj = nn.Linear(conv_channels, d_model)
            context_size += 2 * conv_channels
        self.context_encoder = nn.Sequential(
            nn.Linear(context_size, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        if use_direction:
            self.direction_embedding = nn.Parameter(
                torch.zeros(N_ACTIONS, d_model))
        else:
            self.register_buffer("direction_embedding",
                                 torch.zeros(N_ACTIONS, d_model))
        self.token_norm = nn.LayerNorm(d_model)

        if use_mixer:
            layer = nn.TransformerEncoderLayer(
                d_model, n_heads, dim_feedforward=2 * d_model,
                dropout=dropout, activation="gelu", batch_first=True,
                norm_first=True)
            self.mixer = nn.TransformerEncoder(
                layer, n_layers, enable_nested_tensor=False)

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x):
        """Return (B, N_ACTIONS) logits; illegal moves get MASK_VALUE.

        Arguments:
            x: (B, INPUT_SIZE) batch of flat inputs from
                data.state_to_tensor, or (B, GRID_INPUT_SIZE) with the
                maze channels when ``use_grid`` is set.
        """
        acts, glob, grid = split_input(x)
        legal = legal_mask(x)

        tokens = self.move_encoder(acts) + self.direction_embedding
        context = glob
        if self.use_grid:
            if grid is None:
                raise ValueError("use_grid needs inputs built with "
                                 "state_to_tensor(state, with_grid=True)")
            neighbours, pooled = self.maze(grid)
            tokens = tokens + self.cell_proj(neighbours)
            context = torch.cat([glob, pooled], dim=1)
        tokens = self.token_norm(tokens + self.context_encoder(context)[
            :, None, :])

        if self.use_mixer:
            # Illegal moves are hidden from attention. A state without
            # any legal move cannot happen; it is guarded against anyway.
            ignore = ~legal & legal.any(dim=1, keepdim=True)
            tokens = self.mixer(tokens, src_key_padding_mask=ignore)

        logits = self.head(tokens).squeeze(-1)
        return logits.masked_fill(~legal, MASK_VALUE)


class LinearPolicy(nn.Module):
    """Ablation baseline: a shared linear score per move.

    This is multinomial logistic regression on the per-move features,
    with one weight vector shared by the four moves.
    """

    def __init__(self):
        super().__init__()
        self.score = nn.Linear(N_ACTION_FEATURES, 1)
        self.direction_bias = nn.Parameter(torch.zeros(N_ACTIONS))

    def forward(self, x):
        """Return (B, N_ACTIONS) logits; illegal moves get MASK_VALUE."""
        acts, _, _ = split_input(x)
        logits = self.score(acts).squeeze(-1) + self.direction_bias
        return logits.masked_fill(~legal_mask(x), MASK_VALUE)
