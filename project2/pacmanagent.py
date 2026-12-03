"""Pacman agent playing the moves predicted by the imitation network."""

import torch

from pacman_module.game import Agent, Directions

from data import (ACTIONS, DEEPEST, LOSES_OFFSET, search_column,
                  split_input, state_to_tensor)


class PacmanAgent(Agent):
    """Agent that plays the network's most probable legal move.

    Decision rule:

    1. The network scores the four moves; illegal moves are masked by the
       network and checked again against the game's legal moves, so the
       agent can never crash the game.
    2. Optional safety veto (``safe=True``, off by default): if the
       preferred move is marked by the depth-3 lookahead as a sure loss
       while another legal move is not, the best-scored move that does
       not surely lose is played instead.

    Why the veto is off: the goal is to imitate the expert, and the
    expert deliberately plays some moves the worst-case search calls
    lost (the real ghosts are not worst-case; see ``expert_analysis`` in
    train.py). With the saved model the veto changes 21 of the 30611
    training decisions, all of which were correct (imitation accuracy
    99.98% -> 99.92%), and none of the 3133 test decisions. Over 100
    test-maze games (``python train.py --games``) it changes no outcome.
    So it only costs fidelity, with no measured gain in play.

    The expert never stops, so ``Stop`` is only returned when no move is
    legal.
    """

    def __init__(self, model, safe=False):
        """
        Initialize the neural network Pacman agent.

        Arguments:
            model: The trained neural network model.
            safe: enable the safety veto described above.
        """
        super().__init__()

        self.model = model.eval()
        self.safe = safe

    def get_action(self, state):
        """
        Return the action chosen by the neural network given the
        current state.

        Arguments:
            state: a GameState object
        """
        x = state_to_tensor(state).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x).squeeze(0)

        legal = set(state.getLegalPacmanActions())
        ranked = [i for i in torch.argsort(logits, descending=True).tolist()
                  if ACTIONS[i] in legal]
        if not ranked:
            return Directions.STOP

        if self.safe:
            acts, _, _ = split_input(x)
            loses = acts[0, :, search_column(DEEPEST, LOSES_OFFSET)] > 0.5
            surviving = [i for i in ranked if not loses[i]]
            if surviving:
                return ACTIONS[surviving[0]]
        return ACTIONS[ranked[0]]
