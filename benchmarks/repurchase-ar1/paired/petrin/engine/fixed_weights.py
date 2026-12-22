"""Cross-check both W2 points with fresh logit starts, original solver, and original W2 weights."""
import numpy as np
from estimation import GMM,US,HERE,SimpleNamespace,evaluate
from pathlib import Path
import sys,json,csv
root=Path(__file__).resolve().parent
def read(folder,name):
    with np.load(folder/(name+'.npz')) as ep:return SimpleNamespace(**dict(ep))
