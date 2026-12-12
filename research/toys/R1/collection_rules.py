"""Collection-side decisions exercised on synthetic data and Vibe receipts."""
import numpy as np


def admitted(confidence, minimum=0.75):
    return np.asarray(confidence) >= minimum


def descending_rounds(rounds):
    # A stable sort keeps the order of examples inside each collection round.
    return np.argsort(-np.asarray(rounds), kind="stable")


def first_unreliable(readiness, minimum=0.75):
    indices = np.flatnonzero(np.asarray(readiness) < minimum)
    return int(indices[0]) if len(indices) else None
