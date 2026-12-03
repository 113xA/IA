"""Pacman agent playing the moves predicted by the imitation network."""

import torch

from pacman_module.game import Agent, Directions

from data import (ACTIONS, LOSES_OFFSET, search_column, split_input,
                  state_to_tensor)


class PacmanAgent(Agent):
    """Agent that plays the network's most probable move, with a veto.

    Decision rule:

    1. The network scores the four moves; illegal moves are masked by the
       network and checked again against the game's legal moves, so the
       agent can never crash the game.
    2. Safety veto (``safe=True``): if the preferred move is marked by
       the depth-3 lookahead as a sure loss while another legal move is
       not, the best-scored move that does not surely lose is played.

    The veto trades a little imitation fidelity for safety. The expert
    itself sometimes plays a move the lookahead marks as lost (``python
    train.py`` prints how often), mostly when every move loses, where
    the veto does nothing. With the saved model, the veto changes 19 of
    the 30611 training decisions (imitation accuracy 99.97% -> 99.91%)
    and none of the 3133 test decisions. The leaderboard predictions do
    not use the veto (write_submission.py takes the plain network
    output), since they are scored on imitation accuracy only.

    The expert never stops, so ``Stop`` is only returned when no move is
    legal.
    """

    def __init__(self, model, safe=True):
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
            _, acts, _ = split_input(x)
            loses = acts[0, :, search_column(3, LOSES_OFFSET)] > 0.5
            surviving = [i for i in ranked if not loses[i]]
            if surviving:
                return ACTIONS[surviving[0]]
        return ACTIONS[ranked[0]]
