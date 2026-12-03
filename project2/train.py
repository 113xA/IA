"""Training and evaluation of the imitation-learning network.

Usage:
    uv run python train.py           analysis, validation, final training
    uv run python train.py --cv      5-fold ablation and settings study
    uv run python train.py --games   game-level evaluation of the agent

Evaluation strategy:

* Validation by maze. The leaderboard test set only contains mazes that
  never appear in the training set, and states of one game look alike,
  so a random split of the states would be too optimistic. Whole mazes
  are held out instead (``split_by_maze``, ``maze_folds``).
* Baseline. Every model is compared with the plain rule "play the first
  best move of the depth-3 lookahead" (``rule_predictions``), to check
  that the network learns more than this single feature.
* The number reported is the accuracy after the last epoch, with the
  same schedule as the saved model (which is then retrained on all the
  mazes); no checkpoint is picked on validation.
* Caveat: the settings and the architecture were chosen on the same 5
  folds that are reported below, so the reported accuracies are
  slightly optimistic; the differences between the best variants are
  within one standard deviation anyway.
* Game level (``evaluate_games``): imitation accuracy says nothing about
  how the agent plays, so the agent also plays games on mazes of the
  test set (never seen in training), with and without its safety veto.

Training strategy:

* Loss: cross-entropy with label smoothing restricted to the legal
  moves (``LegalSmoothingLoss``).
* AdamW (weight decay) with a one-cycle learning-rate schedule and
  gradient clipping; dropout in the network. The schedule ends with a
  tiny learning rate, so the last epoch is stable and no early stopping
  is needed.
* No mirror augmentation. Flipping the maze would look like free data,
  but the expert breaks ties between equally good moves in a fixed
  North, South, East, West order (``expert_analysis`` measures it), and
  a mirror does not preserve that order: mirrored samples would teach
  wrong tie-breaks.
* Final model: trained on all the mazes with the same schedule.

Results of ``--cv`` (5 folds grouped by maze, 30611 states, accuracy in
% as mean +- std over folds, and training time per fold on CPU)::

    depth-3 rule (no learning)              99.84 +- 0.08     0 s
    linear policy (logistic regression)     98.01 +- 0.25     3 s
    move MLP (final model)                  99.96 +- 0.03     6 s
    move tokens + attention mixer           99.94 +- 0.04    21 s
    move tokens + mixer + CNN               99.94 +- 0.05   118 s
    MLP, hand-made features only            90.73 +- 0.74     6 s
    MLP, lookahead features only            99.84 +- 0.08     6 s
    MLP, no depth-1/2 lookahead features    99.96 +- 0.03     6 s
    MLP, no direction embedding             99.96 +- 0.03     6 s
    MLP, label smoothing 0                  99.94 +- 0.05     6 s
    MLP, label smoothing 0.1                99.96 +- 0.03     6 s
    MLP, 10 epochs                          99.94 +- 0.04     3 s
    MLP, 40 epochs                          99.96 +- 0.03    12 s

What it shows:

* The final network makes four times fewer errors than the depth-3
  rule (0.04% vs 0.16%). ``expert_analysis`` explains the rule's 48
  errors: 6 in states where every move loses, 21 where the expert plays
  a move the worst-case search calls lost although a safe move exists
  (the real ghosts are not worst-case), 18 where the expert takes a
  later tied best move, 3 others.
* Both feature groups are needed. Lookahead features alone give exactly
  the rule's accuracy; hand-made features alone give 90.7%. Together,
  the hand-made features let the network recognise the states where
  the expert departs from the worst-case search.
* Depth-1/2 lookahead features and the direction embedding have no
  measurable effect. They are kept: the shallow depths are used by
  ``expert_analysis`` (they show why depth 3 is the right horizon), and
  both are cheap.
* A linear policy (98.0%) is worse than the rule: the features must be
  combined non-linearly.
* The attention mixer and the CNN maze branch do not improve accuracy
  (within one standard deviation) and cost 3x and 20x more training
  time. The final model is therefore the simplest one, the shared
  per-move MLP; the two branches stay as ``PacmanNetwork`` options so
  the study can be re-run.
* Settings: label smoothing 0.05 and 20 epochs are kept. Their
  alternatives are within one standard deviation; 10 epochs or no
  smoothing are slightly worse, 40 epochs or smoothing 0.1 are not
  better.

Results of ``--games`` (100 games, each from a copy of a random
test-set state: unseen maze, usually mid-game; SmartyGhost +
GreedyGhost; median game length 14 moves)::

    network          42 wins, 58 losses, mean score gained -75.6
    network + veto   42 wins, 58 losses, mean score gained -75.7
    depth-3 rule     42 wins, 58 losses, mean score gained -75.7

The three agents have the same wins and losses (the mean score gained
differs by 0.1 only): the network plays like the search it imitates,
and the safety veto of ``PacmanAgent`` changes a few moves but no
outcome, so it is off by default. These games are hard
(adversarial SmartyGhost, positions taken in the middle of a game);
from the start of ``test_layout`` the agent wins (run.py).
"""

import argparse
import pickle
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from architecture import LinearPolicy, PacmanNetwork
from data import (ACTIONS, DEEPEST, FIRST_BEST_OFFSET, GLOBAL_HAND_COLUMNS,
                  GLOBAL_SEARCH_COLUMNS, HAND_COLUMNS, INPUT_SIZE,
                  IS_BEST_OFFSET, LOSES_OFFSET, N_SEARCH_FEATURES,
                  SEARCH_COLUMNS, SEARCH_DEPTHS, PacmanDataset, legal_mask,
                  search_column, split_input, state_to_tensor)
from pacman_module.game import Agent
from pacman_module.ghostAgents import GreedyGhost, SmartyGhost
from pacmanagent import PacmanAgent

SEED = 42
PREDICT_BATCH = 2048   # samples per forward pass when predicting
MAX_GAME_MOVES = 300   # a game longer than this counts as unfinished


class LegalSmoothingLoss(nn.Module):
    """Cross-entropy with label smoothing restricted to legal moves.

    Standard label smoothing would also give some target probability to
    illegal moves, whose logits are masked to a huge negative value: each
    illegal move would add a near-constant ~(smoothing / 4) * 1e4 to the
    loss, making its value meaningless, and the smoothing actually
    applied to the legal moves would be weaker than asked. Here the
    smoothing mass is only spread over the legal moves. Its effect is
    measured by the "label smoothing" rows of the ``--cv`` study.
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


def rule_predictions(x, depth=DEEPEST):
    """Moves chosen by the lookahead rule alone (first best move)."""
    acts, _, _ = split_input(x)
    return acts[:, :, search_column(depth, FIRST_BEST_OFFSET)].argmax(dim=1)


def expert_analysis(x, y):
    """Print the evidence behind the main design choices.

    1. How well the "first best move" of each lookahead depth matches
       the expert (why the lookahead features exist, and why depth 3).
    2. When several moves are equally good at depth 3, does the expert
       take the first or the last of them in North/South/East/West
       order (why there is no mirror augmentation)?
    3. Why the depth-3 rule fails: a breakdown of its errors. This
       shows what is left for the network to learn.
    """
    for depth in SEARCH_DEPTHS:
        acc = (rule_predictions(x, depth) == y).float().mean()
        print(f"  depth-{depth} rule matches the expert: {acc:.4f}")

    acts, _, _ = split_input(x)
    rows = torch.arange(len(y))
    best = acts[:, :, search_column(DEEPEST, IS_BEST_OFFSET)] > 0.5
    loses = acts[:, :, search_column(DEEPEST, LOSES_OFFSET)] > 0.5
    legal = legal_mask(x)

    ties = best.sum(dim=1) > 1
    chosen = best[rows, y] & ties
    order = torch.arange(len(ACTIONS)).expand(len(y), -1)
    first = torch.where(best, order, 99).min(dim=1).values
    last = torch.where(best, order, -1).max(dim=1).values
    n = max(int(chosen.sum()), 1)
    print(f"  {int(ties.sum())} states with tied best moves; the expert "
          f"takes the first one in {(first == y)[chosen].sum() / n:.3f} "
          f"and the last one in {(last == y)[chosen].sum() / n:.3f} "
          f"of them")

    wrong = rule_predictions(x) != y
    all_lose = loses.sum(dim=1) == legal.sum(dim=1)
    risky = loses[rows, y] & ~all_lose
    later_tie = best[rows, y] & ~all_lose
    other = wrong & ~all_lose & ~risky & ~later_tie
    print(f"  {int(wrong.sum())} rule errors: {int((wrong & all_lose).sum())}"
          f" where every move loses, {int((wrong & risky).sum())} where the "
          f"expert plays a move the search calls lost while a safe move "
          f"exists, {int((wrong & later_tie).sum())} where it picks a later"
          f" tied best move, {int(other.sum())} other")


def play_game(start, pacman, ghosts):
    """Play one game from a copy of the GameState ``start``.

    A minimal copy of the game loop of pacman.py, with a move limit.
    Starting from the state itself (not a rebuilt layout) keeps
    everything: food under a ghost, ghost headings, stacked ghosts.

    Returns:
        (score gained, number of Pacman moves, outcome) with outcome
        'win', 'loss' or 'unfinished' (after MAX_GAME_MOVES moves).
    """
    state = start.deepCopy()
    for move in range(1, MAX_GAME_MOVES + 1):
        for agent in [pacman] + ghosts:
            index = 0 if agent is pacman else agent.index
            state = state.generateSuccessor(index, agent.get_action(state))
            if state.isWin() or state.isLose():
                outcome = "win" if state.isWin() else "loss"
                return state.getScore() - start.getScore(), move, outcome
    return state.getScore() - start.getScore(), MAX_GAME_MOVES, "unfinished"


class RuleAgent(Agent):
    """Reference agent playing the first best depth-3 lookahead move."""

    def get_action(self, state):
        """Return the rule's move for ``state``."""
        x = state_to_tensor(state).unsqueeze(0)
        return ACTIONS[rule_predictions(x).item()]


def evaluate_games(model, path="datasets/pacman_test.pkl", n_games=100):
    """Play games on test-set mazes with three agents.

    Agents: the network agent, the network agent with its safety veto,
    and the depth-3 lookahead rule. Every game starts from a copy of a
    random test-set state (unseen maze, usually mid-game); ghost 1 is a
    SmartyGhost and ghost 2 a GreedyGhost, as in run.py, with the same
    random seeds for every agent.
    """
    # The pickle is the course-provided test set (trusted source).
    with open(path, "rb") as f:
        states = pickle.load(f)
    picks = random.Random(SEED).sample(range(len(states)), n_games)
    agents = {"network": PacmanAgent(model),
              "network + veto": PacmanAgent(model, safe=True),
              "depth-3 rule": RuleAgent()}
    for name, agent in agents.items():
        results = []
        for game, i in enumerate(picks):
            random.seed(SEED + game)
            np.random.seed(SEED + game)
            n_ghosts = states[i].getNumAgents() - 1
            ghosts = [SmartyGhost(1), GreedyGhost(2)][:n_ghosts]
            results.append(play_game(states[i], agent, ghosts))
        gains = np.array([r[0] for r in results])
        moves = np.array([r[1] for r in results])
        outcomes = [r[2] for r in results]
        print(f"  {name:15s} {outcomes.count('win')} wins, "
              f"{outcomes.count('loss')} losses, "
              f"{outcomes.count('unfinished')} unfinished out of "
              f"{n_games}; mean score gained {gains.mean():.1f}, "
              f"median game length {np.median(moves):.0f} moves")


class Pipeline(nn.Module):
    """Dataset, model and training/evaluation routines.

    Arguments:
        path: The file path to the pickled dataset.
        epochs, batch_size, lr, weight_decay: optimisation settings.
        label_smoothing: smoothing of LegalSmoothingLoss.
        val_fraction: fraction of the mazes held out for validation.
        with_grid: also build the maze channels (needed by the CNN
            variant of the ablation study only).
    """

    def __init__(self, path, epochs=20, batch_size=256, lr=2e-3,
                 weight_decay=1e-2, label_smoothing=0.05,
                 val_fraction=0.15, with_grid=False):
        """
        Initialize your training pipeline.

        Arguments:
            path: The file path to the pickled dataset.
        """
        super().__init__()

        torch.manual_seed(SEED)

        self.path = path
        self.dataset = PacmanDataset(self.path, with_grid)
        self.model = PacmanNetwork()

        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.val_fraction = val_fraction
        self.criterion = LegalSmoothingLoss(label_smoothing)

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
            for start in range(0, len(idx), PREDICT_BATCH):
                x = self.dataset.inputs[idx[start:start + PREDICT_BATCH]]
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
                (used by the ablation to drop or hide features).
            verbose: print one line per epoch.

        Returns:
            The validation accuracy after the last epoch (None without a
            validation set).
        """
        x, y = self.dataset.inputs, self.dataset.actions
        loader = DataLoader(TensorDataset(x[train_idx], y[train_idx]),
                            batch_size=self.batch_size, shuffle=True,
                            drop_last=True)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.lr, epochs=self.epochs,
            steps_per_epoch=len(loader), pct_start=0.15)

        val_acc = None
        for epoch in range(1, self.epochs + 1):
            model.train()
            total_loss = 0.0
            for xb, yb in loader:
                if transform is not None:
                    xb = transform(xb)
                loss = self.criterion(model(xb), yb, legal_mask(xb))
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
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

    def cross_validate(self, k=5, only=None):
        """Ablation and settings study on k maze folds.

        ``only`` optionally restricts the study to the variants whose
        names it lists.

        Each variant is (model factory, input transform, settings). The
        transforms drop the maze channels (all variants but the CNN one)
        or hide a feature group by zeroing it.
        """
        def keep(acts_cols=None, glob_cols=None, grid=False):
            """Transform keeping the base input (and maze channels if
            ``grid``), with some feature columns zeroed."""
            def transform(x):
                if not grid:
                    x = x[:, :INPUT_SIZE]
                if acts_cols is None and glob_cols is None:
                    return x
                x = x.clone()
                acts, glob, _ = split_input(x)
                if acts_cols is not None:
                    acts[:, :, acts_cols] = 0.0
                if glob_cols is not None:
                    glob[:, glob_cols] = 0.0
                return x
            return transform

        final = (PacmanNetwork, keep(), {})
        shallow_columns = [
            search_column(depth, offset) for depth in SEARCH_DEPTHS[:-1]
            for offset in range(N_SEARCH_FEATURES)]
        variants = {
            "depth-3 rule (no learning)": None,
            "linear policy (logistic regression)":
                (LinearPolicy, keep(), {}),
            "move MLP (final model)": final,
            "move tokens + attention mixer":
                (lambda: PacmanNetwork(use_mixer=True), keep(), {}),
            "move tokens + mixer + CNN":
                (lambda: PacmanNetwork(use_mixer=True, use_grid=True),
                 keep(grid=True), {}),
            "MLP, hand-made features only":
                (PacmanNetwork, keep(SEARCH_COLUMNS, GLOBAL_SEARCH_COLUMNS),
                 {}),
            "MLP, lookahead features only":
                (PacmanNetwork, keep(HAND_COLUMNS, GLOBAL_HAND_COLUMNS), {}),
            "MLP, no depth-1/2 lookahead features":
                (PacmanNetwork, keep(shallow_columns), {}),
            "MLP, no direction embedding":
                (lambda: PacmanNetwork(use_direction=False), keep(), {}),
            "MLP, label smoothing 0": (*final[:2], {"smoothing": 0.0}),
            "MLP, label smoothing 0.1": (*final[:2], {"smoothing": 0.1}),
            "MLP, 10 epochs": (*final[:2], {"epochs": 10}),
            "MLP, 40 epochs": (*final[:2], {"epochs": 40}),
        }
        y = self.dataset.actions
        for name, variant in variants.items():
            if only is not None and name not in only:
                continue
            scores, start = [], time.time()
            for fold, (train_idx, val_idx) in enumerate(self.maze_folds(k)):
                if variant is None:
                    pred = rule_predictions(self.dataset.inputs[val_idx])
                    scores.append((pred == y[val_idx]).float().mean())
                    continue
                make_model, transform, settings = variant
                saved = (self.epochs, self.criterion.smoothing)
                self.epochs = settings.get("epochs", self.epochs)
                self.criterion.smoothing = settings.get(
                    "smoothing", self.criterion.smoothing)
                torch.manual_seed(SEED + fold)
                scores.append(self.fit(make_model(), train_idx, val_idx,
                                       transform, verbose=False))
                self.epochs, self.criterion.smoothing = saved
            scores = 100 * np.array(scores, dtype=float)
            seconds = (time.time() - start) / k
            print(f"    {name:38s} {scores.mean():6.2f} +- "
                  f"{scores.std():.2f}   {seconds:5.0f} s", flush=True)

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
                        help="run the 5-fold ablation and settings study")
    parser.add_argument("--games", action="store_true",
                        help="play test-maze games with the saved model")
    args = parser.parse_args()

    if args.games:
        network = PacmanNetwork()
        network.load_state_dict(torch.load("pacman_model.pth",
                                           map_location="cpu"))
        evaluate_games(network.eval())
    elif args.cv:
        Pipeline(path="datasets/pacman_dataset.pkl",
                 with_grid=True).cross_validate()
    else:
        Pipeline(path="datasets/pacman_dataset.pkl").train()
