# title: Tic-tac-toe Q-network (self-play DQN)
# description: The Q-network from the AI 4200 self-play lecture and the in-browser tic-tac-toe learner. It reads the board as 9 numbers from the point of view of the player to move (+1 mine, −1 theirs, 0 empty) and returns 9 scores, Q̂, one per square; the player takes the highest empty square. Two hidden layers of 128 with SiLU; one network plays both sides by flipping the board's signs, and it learns only from +1 for three in a row. 18,953 parameters.
# category: MLPs
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, squares=9, width=128):
        super().__init__()
        self.fc1 = nn.Linear(squares, width)
        self.fc2 = nn.Linear(width, width)
        self.fc3 = nn.Linear(width, squares)

    def forward(self, x):
        x = F.silu(self.fc1(x))
        x = F.silu(self.fc2(x))
        return self.fc3(x)
