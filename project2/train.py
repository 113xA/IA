"""Training and evaluation of the imitation-learning network.

Usage:
    uv run python train.py         analysis, validation, final training
    uv run python train.py --cv    5-fold ablation study (about 20 min)

Evaluation strategy:

* Validation by maze. The leaderboard test set only contains mazes that
  never appear in the training set, and states of one game look alike,
  so a random split of the states would be too optimistic. Whole mazes
  are held out instead (``split_by_maze``, ``maze_folds``).
* Baseline. Every model is compared with the plain rule "play the first
  best move of the depth-3 lookahead" (``rule_predictions``), to check
  that the network learns more than this single feature.
* The number reported is the accuracy of the last epoch, i.e. of the
  model that is actually saved; no checkpoint is picked on the
  validation set.

Training strategy:

* Loss: cross-entropy with label smoothing restricted to the legal
  moves (``LegalSmoothingLoss``); smoothing keeps the network from being
  over-confident on the few states where the expert is not consistent.
* AdamW (weight decay) with a one-cycle learning-rate schedule and
  gradient clipping; dropout in the network. The schedule ends with a
  tiny learning rate, so the last epoch is stable and no early stopping
  is needed.
* No mirror augmentation. Flipping the maze would look like free data,
  but the expert breaks ties between equally good moves in a fixed
  North, South, East, West order: in the 12590 training states with
  tied best moves it takes the first one 99.9% of the time
  (``expert_analysis`` prints it). A mirror does not preserve that
  order, so mirrored samples would teach wrong tie-breaks.
* Final model: trained on all the mazes with the same schedule.

Ablation (``--cv``, 5 folds grouped by maze, accuracy mean +- std over
folds, 30611 states)::

    depth-3 rule (no learning)             99.84 +- 0.08
    linear policy (logistic regression)    98.02 +- 0.23
    move MLP, no mixer, no CNN (final)     99.95 +- 0.04
    move tokens + mixer                    99.94 +- 0.04
    move tokens + mixer + CNN              99.92 +- 0.04
    MLP, hand features only                91.96 +- 0.50
    MLP, lookahead features only           99.95 +- 0.04

What it shows:

* The network divides the errors of the depth-3 rule by about three
  (0.16% -> 0.05%): it learns where the rule's verdict does not match
  the expert. Most rule errors are in lost positions, where every move
  has the same minimax value and the other features decide.
* A linear policy is worse than the rule: combining the features needs
  a non-linear model.
* Lookahead features carry nearly all the information. Without them the
  model stays near 92%, the level of our first CNN + attention model on
  hand-made features (about 94%).
* The attention mixer and the CNN maze branch do not improve accuracy
  (differences within one standard deviation) and make the model
  bigger and four times slower to train. The final model is therefore
  the simplest one: the shared per-move MLP. The two branches are kept
  as options of ``PacmanNetwork`` so the study can be re-run.
* The hand-made features add nothing measurable on top of the lookahead
  features on this data, but they are cheap, they make the model work
  on its own when the lookahead is uninformative (92% alone) and they
  are kept for robustness.
"""

import argparse

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from architecture import LinearPolicy, PacmanNetwork
from data import (ACTIONS, FIRST_BEST_OFFSET, HAND_COLUMNS, LOSES_OFFSET,
                  N_GLOBAL_FEATURES, SEARCH_COLUMNS, SEARCH_DEPTHS,
                  PacmanDataset, legal_mask, search_column, split_input)

SEED = 42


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

    def forward(self, logits, target, legal):
        """Mean loss of a batch.

        Arguments:
            logits: (B, N_ACTIONS) network outputs.
            target: (B,) expert move indices.
            legal: (B, N_ACTIONS) boolean legal-move mask.
        """
        legal = legal.float()
        log_p = torch.log_softmax(logits, dim=1)
        nll = -log_p.gather(1, target[:, None]).squeeze(1)
        smooth = -(log_p * legal).sum(dim=1) / legal.sum(dim=1)
        return ((1 - self.smoothing) * nll + self.smoothing * smooth).mean()


def rule_predictions(x, depth=3):
    """Moves chosen by the lookahead rule alone (first best move)."""
    _, acts, _ = split_input(x)
    return acts[:, :, search_column(depth, FIRST_BEST_OFFSET)].argmax(dim=1)


def expert_analysis(x, y):
    """Print the evidence behind the main design choices.

    1. How well the "first best move" of each lookahead depth matches
       the expert (why the lookahead features exist, and why depth 3).
    2. When several moves are equally good at depth 3, does the expert
       take the first or the last of them in North/South/East/West
       order (why there is no mirror augmentation)?
    3. How often the expert plays a move the lookahead marks as a sure
       loss, and in how many of those states every move loses (why the
       agent may veto losing moves, see pacmanagent.py).
    """
    for depth in SEARCH_DEPTHS:
        acc = (rule_predictions(x, depth) == y).float().mean()
        print(f"  depth-{depth} rule matches the expert: {acc:.4f}")

    _, acts, _ = split_input(x)
    best = acts[:, :, search_column(3, 1)] > 0.5
    ties = best.sum(dim=1) > 1
    chosen = best[torch.arange(len(y)), y] & ties
    order = torch.arange(len(ACTIONS)).expand(len(y), -1)
    first = torch.where(best, order, 99).min(dim=1).values
    last = torch.where(best, order, -1).max(dim=1).values
    n = max(int(chosen.sum()), 1)
    print(f"  {int(ties.sum())} states with tied best moves; the expert "
          f"takes the first one in {(first == y)[chosen].sum() / n:.3f} "
          f"and the last one in {(last == y)[chosen].sum() / n:.3f} "
          f"of them")

    loses = acts[:, :, search_column(3, LOSES_OFFSET)] > 0.5
    picked_loss = loses[torch.arange(len(y)), y]
    all_lose = loses.sum(dim=1) == legal_mask(x).sum(dim=1)
    print(f"  expert plays a sure-loss move in {int(picked_loss.sum())} "
          f"states; every move loses in {int(all_lose[picked_loss].sum())}"
          f" of them")


class Pipeline(nn.Module):
    def __init__(self, path, epochs=20, batch_size=256, lr=2e-3,
                 weight_decay=1e-2, label_smoothing=0.05,
                 val_fraction=0.15):
        """
        Initialize your training pipeline.

        Arguments:
            path: The file path to the pickled dataset.
            epochs, batch_size, lr, weight_decay: optimisation settings.
            label_smoothing: smoothing of LegalSmoothingLoss.
            val_fraction: fraction of the mazes held out for validation.
        """
        super().__init__()

        torch.manual_seed(SEED)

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

    def _shuffled_mazes(self):
        """Maze ids in a fixed random order."""
        mazes = torch.unique(self.dataset.groups)
        gen = torch.Generator().manual_seed(SEED)
        return mazes[torch.randperm(len(mazes), generator=gen)]

    def split_by_maze(self):
        """Return train/validation index tensors with disjoint mazes."""
        mazes = self._shuffled_mazes()
        n_val = int(len(mazes) * self.val_fraction)
        val = torch.isin(self.dataset.groups, mazes[:n_val])
        return (~val).nonzero().squeeze(1), val.nonzero().squeeze(1)

    def maze_folds(self, k=5):
        """Yield k (train, validation) index pairs; folds split mazes."""
        mazes = self._shuffled_mazes()
        for fold in range(k):
            val = torch.isin(self.dataset.groups, mazes[fold::k])
            yield (~val).nonzero().squeeze(1), val.nonzero().squeeze(1)

    def predict(self, model, idx, transform=None):
        """Predicted move indices of the samples ``idx``."""
        model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(idx), 2048):
                x = self.dataset.inputs[idx[start:start + 2048]]
                if transform is not None:
                    x = transform(x)
                preds.append(model(x).argmax(dim=1))
        return torch.cat(preds)

    def fit(self, model, train_idx, val_idx=None, transform=None,
            verbose=True):
        """Train ``model`` on the ``train_idx`` samples.

        Arguments:
            model: network to train (in place).
            train_idx, val_idx: sample indices; val_idx may be None.
            transform: optional function applied to every input batch
                (used by the ablation to hide feature groups).
            verbose: print one line per epoch.

        Returns:
            The validation accuracy after the last epoch (None without a
            validation set).
        """
        x, y = self.dataset.inputs, self.dataset.actions
        loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]),
                            batch_size=self.batch_size, shuffle=True,
                            drop_last=True)
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=self.lr, epochs=self.epochs,
            steps_per_epoch=len(loader), pct_start=0.15)

        val_acc = None
        for epoch in range(1, self.epochs + 1):
            model.train()
            total_loss = 0.0
            for xb, yb in loader:
                if transform is not None:
                    xb = transform(xb)
                loss = self.criterion(model(xb), yb, legal_mask(xb))
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                self.optimizer.step()
                scheduler.step()
                total_loss += loss.item()
            message = f"epoch {epoch:3d} | loss {total_loss / len(loader):.4f}"
            if val_idx is not None:
                pred = self.predict(model, val_idx, transform)
                val_acc = (pred == y[val_idx]).float().mean().item()
                message += f" | val acc {val_acc:.4f}"
            if verbose:
                print(message)
        return val_acc

    def cross_validate(self, k=5):
        """Ablation study: compare model variants on k maze folds."""
        def hide(columns, glob_columns=()):
            """Return a transform that zeroes some feature columns."""
            def transform(x):
                grid, acts, glob = split_input(x.clone())
                acts[:, :, columns] = 0.0
                glob[:, list(glob_columns)] = 0.0
                return torch.cat([grid.flatten(1), acts.flatten(1), glob],
                                 dim=1)
            return transform

        search_globals = (N_GLOBAL_FEATURES - 2, N_GLOBAL_FEATURES - 1)
        variants = {
            "depth-3 rule (no learning)": None,
            "linear policy (logistic regression)":
                (lambda: LinearPolicy(), None),
            "move MLP, no mixer, no CNN (final)":
                (lambda: PacmanNetwork(), None),
            "move tokens + mixer":
                (lambda: PacmanNetwork(use_mixer=True), None),
            "move tokens + mixer + CNN":
                (lambda: PacmanNetwork(use_mixer=True, use_grid=True), None),
            "MLP, hand features only":
                (lambda: PacmanNetwork(),
                 hide(SEARCH_COLUMNS, search_globals)),
            "MLP, lookahead features only":
                (lambda: PacmanNetwork(), hide(HAND_COLUMNS)),
        }
        y = self.dataset.actions
        for name, variant in variants.items():
            scores = []
            for fold, (train_idx, val_idx) in enumerate(self.maze_folds(k)):
                if variant is None:
                    pred = rule_predictions(self.dataset.inputs[val_idx])
                    scores.append((pred == y[val_idx]).float().mean())
                    continue
                make_model, transform = variant
                torch.manual_seed(SEED + fold)
                scores.append(self.fit(make_model(), train_idx, val_idx,
                                       transform, verbose=False))
            scores = 100 * np.array(scores, dtype=float)
            print(f"{name:38s} {scores.mean():.2f} +- {scores.std():.2f}",
                  flush=True)

    def train(self):
        print("Beginning of the training of your network...")
        x, y = self.dataset.inputs, self.dataset.actions
        print("Expert analysis (all training states):")
        expert_analysis(x, y)

        # 1. Check generalisation on held-out mazes.
        train_idx, val_idx = self.split_by_maze()
        print(f"{len(train_idx)} training / {len(val_idx)} validation "
              f"samples (validation mazes unseen in training)")
        rule_ok = rule_predictions(x[val_idx]) == y[val_idx]
        val_acc = self.fit(self.model, train_idx, val_idx)
        net_ok = self.predict(self.model, val_idx) == y[val_idx]
        print(f"Validation accuracy: network {val_acc:.4f}, depth-3 rule "
              f"{rule_ok.float().mean():.4f} ({int((~net_ok).sum())} vs "
              f"{int((~rule_ok).sum())} errors on {len(val_idx)} states)")

        # 2. Train again on every maze with the same schedule.
        torch.manual_seed(SEED)
        self.model = PacmanNetwork()
        self.fit(self.model, torch.arange(len(self.dataset)))

        torch.save(self.model.state_dict(), "pacman_model.pth")
        print("Model saved !")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Pacman network.")
    parser.add_argument("--cv", action="store_true",
                        help="run the 5-fold ablation study instead")
    args = parser.parse_args()

    pipeline = Pipeline(path="datasets/pacman_dataset.pkl")
    if args.cv:
        pipeline.cross_validate()
    else:
        pipeline.train()
