"""Third step: the judge weighs the 24 measurements of a place and gives it a score, and the score its chance to be a mound."""
import numpy as np

from .measure import NAMES

_at = {n: i for i, n in enumerate(NAMES)}
USED = [n for n in NAMES if not n.startswith("gap")] + ["search2", "width2"]


def table(x):
    """Measurements (places x 24) -> the columns the judge was trained on."""
    c = {n: x[:, i] for n, i in _at.items()}
    c["height"] = np.log(np.maximum(c["height"], 0.05))
    c["width"] = np.log(np.maximum(c["width"], 4))
    c["search"] = np.clip(c["search"], -12, 12)
    c["search2"] = c["search"] ** 2 / 10
    c["width2"] = (c["width"] - 3.4) ** 2
    c["profile"] = np.log1p(c["profile"])
    return np.stack([c[n] for n in USED], 1)


def score(x, judge):
    """Log-odds given by one version of the judge."""
    return judge["bias"] + ((table(x) - judge["mean"]) / judge["spread"]) @ judge["weight"]


def has_gaps(x):
    """Too much terrain is missing around the place to judge it."""
    return (x[:, _at["gap80"]] > 0.02) | (x[:, _at["gap200"]] > 0.05)


def chance(value, curve):
    """Score -> share of places with that score that were read as mounds in the blind tests, to the nearest 5 %."""
    return round(20 * float(np.interp(value, curve["score"], curve["chance"]))) / 20


def place(e, n, x, value, model):
    """What is kept about a place. On hillsides the score was never tested, so they get no chance."""
    slope = float(x[_at["slope"]])
    kind = "hillside" if slope > model.limits["slope"] else "probable" if value >= model.limits["probable"] else "look"
    return dict(e=int(e), n=int(n), kind=kind, score=round(value, 2),
                chance=None if kind == "hillside" else chance(value, model.chance),
                height=round(float(x[_at["height"]]), 1), width=int(round(x[_at["width"]])), slope=round(slope, 1))
