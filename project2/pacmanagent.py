import torch

from pacman_module.game import Agent, Directions

from data import ACTIONS, state_to_tensor


class PacmanAgent(Agent):
    def __init__(self, model):
        """
        Initialize the neural network Pacman agent.

        Arguments:
            model: The trained neural network model.
        """
        super().__init__()

        self.model = model.eval()

    def get_action(self, state):
        """
        Return the action chosen by the neural network given the
        current state.

        The network outputs one logit per move (North, South, East,
        West). Illegal moves are already masked by the network; the
        legal moves of the game are checked again here so the agent can
        never crash the game. The most probable legal move is played.
        The expert never stops, so ``Stop`` is only returned when no
        move is legal.

        Arguments:
            state: a GameState object
        """
        x = state_to_tensor(state).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(x).squeeze(0)

        legal = state.getLegalPacmanActions()
        for index in torch.argsort(logits, descending=True).tolist():
            if ACTIONS[index] in legal:
                return ACTIONS[index]
        return Directions.STOP
