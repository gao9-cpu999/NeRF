import torch
import torch.nn as nn

def position_encoding(x, L=10):
    """
    x: (..., 3)
    return: (..., 3 + 3*2*L)
    """
    out = [x]
    for k in range(L):
        freq = 2.0 ** k
        out.append(torch.sin(freq * x))
        out.append(torch.cos(freq * x))
    return torch.cat(out, dim=-1)


class SimpleNeRF(nn.Module):
    def __init__(self, in_dim=63, hidden_dim=32):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.rgb_head = nn.Linear(hidden_dim, 3)
        self.sigma_head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """
        x: (..., in_dim)
        returns:
            rgb: (..., 3)
            sigma: (..., 1)
        """
        h = self.net(x)
        rgb = torch.sigmoid(self.rgb_head(h))
        #sigma = torch.relu(self.sigma_head(h))
        sigma = torch.nn.functional.softplus(self.sigma_head(h))
        return rgb, sigma
