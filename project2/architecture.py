"""CNN mapping the egocentric view to one score (logit) per move."""

import torch.nn as nn

from data import N_CHANNELS, VIEW_H, VIEW_W, legal_mask

MASK_VALUE = -1e4  # logit of moves into a wall: probability ~0


class PacmanNetwork(nn.Module):
    """Two (conv, conv, max-pool) blocks, then an MLP with 4 outputs."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(          # 7 x 39 x 19
            nn.Conv2d(N_CHANNELS, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 32 x 19 x 9
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),                    # 64 x 9 x 4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                       # 2304
            nn.Linear(64 * (VIEW_W // 4) * (VIEW_H // 4), 256),
            nn.ReLU(),
            nn.Linear(256, 4),
        )

    def forward(self, x):
        # Raw logits: CrossEntropyLoss applies the softmax itself.
        logits = self.classifier(self.features(x))
        return logits.masked_fill(~legal_mask(x), MASK_VALUE)
