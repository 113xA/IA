import torch

from pacman_module.game import Agent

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

        Arguments:
            state: a GameState object
        """
        x = state_to_tensor(state).unsqueeze(0)  # batch of one state
        with torch.no_grad():
            # Moves into a wall are masked by the network, so the argmax
            # is always a legal move.
            return ACTIONS[self.model(x).argmax().item()]
