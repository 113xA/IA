"""Training: validation on unseen mazes, then final training on all data.

Run with `uv run python train.py` (about 3 minutes on CPU).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from architecture import PacmanNetwork
from data import PacmanDataset

SEED = 42

# Left-right mirror: East and West swap, in the ghost-heading channels
# (5 <-> 6) and in the labels (2 <-> 3).
MIRROR_CHANNELS = [0, 1, 2, 3, 4, 6, 5]
MIRROR_ACTIONS = torch.tensor([0, 1, 3, 2])


def mirror(x, y):
    """Mirror a batch of views (B, C, W, H) and their labels."""
    return x.flip(2)[:, MIRROR_CHANNELS], MIRROR_ACTIONS[y]


class Pipeline(nn.Module):
    def __init__(self, path, epochs=15, batch_size=128, lr=1e-3,
                 val_fraction=0.15):
        """
        Initialize your training pipeline.

        Arguments:
            path: The file path to the pickled dataset.
        """
        super().__init__()

        torch.manual_seed(SEED)

        self.path = path
        self.dataset = PacmanDataset(self.path)
        self.model = PacmanNetwork()

        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.val_fraction = val_fraction
        self.criterion = nn.CrossEntropyLoss()

    def split_by_maze(self):
        """Train/validation indices; validation mazes are never trained
        on, like the mazes of the test set."""
        mazes = torch.unique(self.dataset.groups)
        gen = torch.Generator().manual_seed(SEED)
        mazes = mazes[torch.randperm(len(mazes), generator=gen)]
        n_val = int(len(mazes) * self.val_fraction)
        val = torch.isin(self.dataset.groups, mazes[:n_val])
        return (~val).nonzero().squeeze(1), val.nonzero().squeeze(1)

    def accuracy(self, model, idx):
        """Share of the states ``idx`` where the expert move is predicted."""
        model.eval()
        correct = 0
        with torch.no_grad():
            for batch in idx.split(1024):  # chunks bound the memory use
                x = self.dataset.inputs[batch].float()
                pred = model(x).argmax(dim=1)
                correct += int((pred == self.dataset.actions[batch]).sum())
        return correct / len(idx)

    def fit(self, model, train_idx, val_idx=None):
        """Mini-batch training with AdamW; random mirroring of half of
        each batch (data augmentation)."""
        x, y = self.dataset.inputs, self.dataset.actions
        loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]),
                            batch_size=self.batch_size, shuffle=True,
                            drop_last=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr)

        for epoch in range(1, self.epochs + 1):
            model.train()
            total = 0.0
            for xb, yb in loader:
                xb = xb.float()
                flip = torch.rand(len(yb)) < 0.5
                xb[flip], yb[flip] = mirror(xb[flip], yb[flip])

                loss = self.criterion(model(xb), yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()

            message = f"epoch {epoch:2d} | loss {total / len(loader):.4f}"
            if val_idx is not None:
                message += f" | val acc {self.accuracy(model, val_idx):.4f}"
            print(message, flush=True)

    def train(self):
        print("Beginning of the training of your network...")

        # 1. Estimate generalisation on held-out mazes.
        train_idx, val_idx = self.split_by_maze()
        print(f"{len(train_idx)} train / {len(val_idx)} validation states")
        self.fit(self.model, train_idx, val_idx)

        # 2. Final model: same recipe, trained on all the data.
        torch.manual_seed(SEED)
        self.model = PacmanNetwork()
        self.fit(self.model, torch.arange(len(self.dataset)))

        torch.save(self.model.state_dict(), "pacman_model.pth")
        print("Model saved !")


if __name__ == "__main__":
    pipeline = Pipeline(path="datasets/pacman_dataset.pkl")
    pipeline.train()
