import importlib.util
import os
import sys

# Only fall back to local src/ when conformal_ivim is not already installed (e.g. wheel verification).
if importlib.util.find_spec("conformal_ivim") is None:
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _SRC = os.path.join(_ROOT, "src")

    for _p in (_SRC, _ROOT):
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)
