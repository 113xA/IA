"""Neural network that scores Pacman's four moves.

The network reads the state as four "action tokens", one per move, and
gives each token a score (logit):

* A fully convolutional branch turns the maze channels into one
  embedding per cell. The embedding of the cell a move leads to is
  gathered and put in that move's token, so the same convolution
  filters judge every direction (the design is translation equivariant).
  Dilated convolutions give each cell a wide view of the maze.
* A shared MLP encodes the hand-made per-action features (food and
  ghost distances, safe area, ...).
* A context vector (global features + pooled maze embedding) and a
  learned embedding of the move direction are added to every token.
* Self-attention layers let the tokens compare with each other, since
  a move is good or bad relative to the other moves.
* A shared head maps each token to a logit. Illegal moves get a very
  low logit, so they are never predicted.
"""

import torch
import torch.nn as nn

from data import (ACTION_VECTORS, N_ACTION_FEATURES, N_ACTIONS,
                  N_CHANNELS, N_GLOBAL_FEATURES, split_input)

MASK_VALUE = -1e4


class ConvBlock(nn.Module):
    """Residual 3x3 convolution block with optional dilation."""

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
        return self.act(x + self.body(x))


class PacmanNetwork(nn.Module):
    """
    Your neural network architecture.
    """
    def __init__(self, conv_channels=32, d_model=64, n_heads=4,
                 n_layers=2, dropout=0.1):
        super().__init__()

        # Maze branch: per-cell embeddings.
        self.stem = nn.Sequential(
            nn.Conv2d(N_CHANNELS, conv_channels, 3, padding=1),
            nn.BatchNorm2d(conv_channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[
            ConvBlock(conv_channels, dilation=d) for d in (1, 2, 4)
        ])
        self.cell_proj = nn.Linear(conv_channels, d_model)

        # Per-action engineered features.
        self.action_mlp = nn.Sequential(
            nn.Linear(N_ACTION_FEATURES, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Context: global features + pooled maze embedding.
        self.context_mlp = nn.Sequential(
            nn.Linear(N_GLOBAL_FEATURES + 2 * conv_channels, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.direction_embedding = nn.Parameter(
            torch.zeros(N_ACTIONS, d_model))
        self.token_norm = nn.LayerNorm(d_model)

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

        self.register_buffer(
            "offsets", torch.tensor(ACTION_VECTORS, dtype=torch.long),
            persistent=False)

    def _neighbour_cells(self, cells, pacman_map):
        """Gather the cell embeddings of the four cells next to Pacman.

        Arguments:
            cells: (B, C, W, H) per-cell embeddings.
            pacman_map: (B, W, H) one-hot map of Pacman's position.

        Returns:
            (B, N_ACTIONS, C) tensor.
        """
        b, c, w, h = cells.shape
        flat = pacman_map.reshape(b, -1).argmax(dim=1)
        px = torch.div(flat, h, rounding_mode="floor")
        py = flat % h
        nx = (px[:, None] + self.offsets[None, :, 0]).clamp(0, w - 1)
        ny = (py[:, None] + self.offsets[None, :, 1]).clamp(0, h - 1)
        index = (nx * h + ny)[:, None, :].expand(b, c, N_ACTIONS)
        return cells.reshape(b, c, -1).gather(2, index).transpose(1, 2)

    def forward(self, x):
        grid, acts, glob = split_input(x)
        legal = acts[:, :, 0] > 0.5

        cells = self.blocks(self.stem(grid))
        neighbours = self.cell_proj(self._neighbour_cells(cells, grid[:, 2]))

        pooled = torch.cat([cells.mean(dim=(2, 3)),
                            cells.amax(dim=(2, 3))], dim=1)
        context = self.context_mlp(torch.cat([glob, pooled], dim=1))

        tokens = (neighbours + self.action_mlp(acts)
                  + context[:, None, :] + self.direction_embedding)
        tokens = self.mixer(self.token_norm(tokens))

        logits = self.head(tokens).squeeze(-1)
        return logits.masked_fill(~legal, MASK_VALUE)
