"""Training of the imitation-learning network.

Strategy:

* Validation by maze. The leaderboard test set only contains mazes that
  never appear in the training set, so a random split of the states
  would be too optimistic (states of one game look alike). Whole mazes
  are held out instead, and the model is judged on them.
* Baseline. The validation accuracy is compared with the plain rule
  "play the first best move of the depth-3 lookahead", to check that the
  network learns more than this single feature.
* Loss: cross-entropy with label smoothing restricted to legal moves
  (see ``LegalSmoothingLoss``).
* Optimiser: AdamW (weight decay) with a one-cycle learning-rate
  schedule and gradient clipping; dropout in the network.
* No mirror augmentation. Flipping the maze would look like free extra
  data, but the expert breaks ties between equally good moves in a fixed
  North, South, East, West order, which a mirror does not preserve. It
  lowered the validation accuracy in our experiments.
* Final model. Once validation has confirmed the setup, the model is
  trained again on all the mazes with the same schedule and saved. The
  one-cycle schedule ends with a tiny learning rate, so the last epoch is
  used and no early stopping is needed.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from architecture import MASK_VALUE, PacmanNetwork
from data import N_BASE_ACTION_FEATURES, PacmanDataset, split_input

SEED = 42

# Column of the "first best move at depth 3" feature (see data.py).
RULE_FEATURE = N_BASE_ACTION_FEATURES + 5 * 2 + 2


class LegalSmoothingLoss(nn.Module):
    """Cross-entropy with label smoothing restricted to legal moves.

    Standard label smoothing would also give some target probability to
    illegal moves, whose logits are masked to a huge negative value: the
    loss would explode and say nothing useful. Here the smoothing mass
    is only spread over the legal moves.
    """

    def __init__(self, smoothing=0.05):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, target):
        legal = (logits > MASK_VALUE / 2).float()
        log_p = torch.log_softmax(logits, dim=1)
        nll = -log_p.gather(1, target[:, None]).squeeze(1)
        smooth = -(log_p * legal).sum(dim=1) / legal.sum(dim=1)
        return ((1 - self.smoothing) * nll + self.smoothing * smooth).mean()


def accuracy(model, loader):
    """Fraction of correctly predicted expert actions."""
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(dim=1) == y).sum().item()
            total += len(y)
    return correct / max(total, 1)


def rule_accuracy(x, y):
    """Accuracy of the depth-3 lookahead rule alone (baseline)."""
    _, acts, _ = split_input(x)
    return (acts[:, :, RULE_FEATURE].argmax(dim=1) == y).float().mean()


class Pipeline(nn.Module):
    def __init__(self, path, epochs=20, batch_size=256, lr=2e-3,
                 weight_decay=1e-2, label_smoothing=0.05,
                 val_fraction=0.15):
        """
        Initialize your training pipeline.

        Arguments:
            path: The file path to the pickled dataset.
        """
        super().__init__()

        torch.manual_seed(SEED)
        np.random.seed(SEED)

        self.path = path
        self.dataset = PacmanDataset(self.path)
        self.model = PacmanNetwork()

        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction

        self.criterion = LegalSmoothingLoss(label_smoothing)
        self.optimizer = None  # Built in fit(), one per run.

    def split_by_maze(self):
        """Return train/validation index tensors with disjoint mazes."""
        groups = self.dataset.groups
        mazes = torch.unique(groups)
        gen = torch.Generator().manual_seed(SEED)
        mazes = mazes[torch.randperm(len(mazes), generator=gen)]
        n_val = int(len(mazes) * self.val_fraction)
        val_mask = torch.isin(groups, mazes[:n_val])
        return (~val_mask).nonzero().squeeze(1), val_mask.nonzero().squeeze(1)

    def fit(self, model, train_idx, val_idx=None):
        """Train ``model`` on the ``train_idx`` samples.

        Returns:
            The best validation accuracy and its epoch (None and the
            last epoch when there is no validation set). With a
            validation set, the best weights are loaded back.
        """
        x, y = self.dataset.inputs, self.dataset.actions
        train_loader = DataLoader(
            TensorDataset(x[train_idx], y[train_idx]),
            batch_size=self.batch_size, shuffle=True, drop_last=True)
        val_loader = None
        if val_idx is not None:
            val_loader = DataLoader(
                TensorDataset(x[val_idx], y[val_idx]), batch_size=1024)

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=self.lr, epochs=self.epochs,
            steps_per_epoch=len(train_loader), pct_start=0.15)

        best_acc, best_epoch, best_state = None, self.epochs, None
        for epoch in range(1, self.epochs + 1):
            model.train()
            total_loss = 0.0
            for xb, yb in train_loader:
                loss = self.criterion(model(xb), yb)
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                self.optimizer.step()
                scheduler.step()
                total_loss += loss.item() * len(yb)
            total_loss /= len(train_loader) * self.batch_size

            message = f"epoch {epoch:3d} | loss {total_loss:.4f}"
            if val_loader is not None:
                val_acc = accuracy(model, val_loader)
                message += f" | val acc {val_acc:.4f}"
                if best_acc is None or val_acc > best_acc:
                    best_acc, best_epoch = val_acc, epoch
                    best_state = copy.deepcopy(model.state_dict())
            print(message)

        if best_state is not None:
            model.load_state_dict(best_state)
        return best_acc, best_epoch

    def train(self):
        print("Beginning of the training of your network...")

        # 1. Check generalisation on held-out mazes.
        train_idx, val_idx = self.split_by_maze()
        x, y = self.dataset.inputs, self.dataset.actions
        print(f"{len(train_idx)} training / {len(val_idx)} validation "
              f"samples (validation mazes unseen in training)")
        print(f"Baseline (depth-3 lookahead rule) val acc: "
              f"{rule_accuracy(x[val_idx], y[val_idx]):.4f}")
        best_acc, best_epoch = self.fit(self.model, train_idx, val_idx)
        print(f"Best validation accuracy {best_acc:.4f} "
              f"at epoch {best_epoch}")

        # 2. Train again on every maze with the same schedule.
        torch.manual_seed(SEED)
        self.model = PacmanNetwork()
        self.fit(self.model, torch.arange(len(self.dataset)))

        torch.save(self.model.state_dict(), "pacman_model.pth")
        print("Model saved !")


if __name__ == "__main__":
    pipeline = Pipeline(path="datasets/pacman_dataset.pkl")
    pipeline.train()
