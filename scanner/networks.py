"""The two small neural networks of the scanner and the files that hold everything the model has learned."""
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(_HERE, "model.pt")
COARSE = os.path.join(_HERE, "coarse.json")     # the judge of coarse relief: learned from the same places, measured at 5 m


class SearchNet(nn.Module):
    """Looks at 192 x 192 m of terrain (96 x 96 cells) and says how much its centre resembles a mound."""

    def __init__(self, channels=3):
        super().__init__()
        layers = []
        for width in (16, 32, 64, 96, 128):
            layers += [nn.Conv2d(channels, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
            channels = width
        self.c = nn.Sequential(*layers)
        self.f = nn.Linear(channels, 1)

    def forward(self, x):
        return self.f(self.c(x).mean((2, 3))).squeeze(1)


class ShapeNet(nn.Module):
    """Looks at 80 x 80 m around a place, in four views of the terrain."""

    def __init__(self, channels=4):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(channels, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                               nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.f = nn.Linear(64, 1)

    def forward(self, x):
        return self.f(self.c(x).flatten(1)).squeeze(1)


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# The search network sees the terrain as its height above the surroundings, at three distances (cells of 2 m, limit in m)
_LEVELS = ((5, 0.5), (10, 0.5), (15, 1.0))


def channels_of_crops(z):
    """N x 1 x 126 x 126 heights -> N x 3 x 96 x 96."""
    z = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
    centre, out = z[:, :, 15:-15, 15:-15], []
    for r, limit in _LEVELS:
        mean, d = F.avg_pool2d(z, 2 * r + 1, 1), 15 - r
        out.append(((centre - mean[:, :, d:mean.shape[2] - d, d:mean.shape[3] - d]) / limit).clamp(-1, 1))
    return torch.cat(out, 1)


def channels_of_map(z):
    """1 x 1 x H x W heights -> 3 x H x W."""
    z = F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return torch.cat([((z - F.avg_pool2d(F.pad(z, (r,) * 4, mode="replicate"), 2 * r + 1, 1)) / limit).clamp(-1, 1)
                      for r, limit in _LEVELS], 1)[0]


class Model:
    """Everything learned: networks, reference shapes, judges."""

    def __init__(self, path=MODEL, where=None):
        self.device = where or device()
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.version = data["version"]
        self.regions = data["regions"]
        self.judges = [{k: v.numpy() for k, v in j.items()} for j in data["judges"]]
        with open(COARSE) as f:
            self.coarse = {k: np.array(v) for k, v in json.load(f).items()}
        self.shapes = {k: v.numpy() for k, v in data["shapes"].items()}
        self.chance = data["chance"]
        self.limits = data["limits"]
        self._search = data["search"]
        self._nets = {}
        self.shape_net = ShapeNet()
        self.shape_net.load_state_dict(data["shape"])
        self.shape_net.to(self.device).eval()

    def version_for(self, e, n):
        """Which of the five versions of the model judges this place: in Dolj, one that has not learned from its 10 km square."""
        a, b = int(e // 10000), int(n // 10000)
        return self.regions.get(f"{a}_{b}", (a + b) % 5)

    def search_nets(self, k):
        if k not in self._nets:
            nets = []
            for state in self._search[k]:
                net = SearchNet()
                net.load_state_dict(state)
                nets.append(net.to(self.device).eval())
            self._nets[k] = nets
        return self._nets[k]

    @torch.no_grad()
    def search_score(self, crops, k):
        """Score of places from their own 126 x 126 crop (2 m cells): mean over 3 networks and 8 orientations."""
        nets, out = self.search_nets(k), []
        for i in range(0, len(crops), 256):
            x = channels_of_crops(torch.from_numpy(crops[i:i + 256]).to(self.device)[:, None])
            total = sum(net(torch.rot90(v, q, (2, 3))) for net in nets for v in (x, x.flip(3)) for q in range(4))
            out.append((total / (8 * len(nets))).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    @torch.no_grad()
    def shape_score(self, stamps):
        """Mound probability of each 4 x 128 x 128 stamp (0-255)."""
        out = [torch.sigmoid(self.shape_net(torch.from_numpy(stamps[i:i + 512]).to(self.device).float() / 255.0)).cpu().numpy()
               for i in range(0, len(stamps), 512)]
        return np.concatenate(out) if out else np.zeros(0, np.float32)
