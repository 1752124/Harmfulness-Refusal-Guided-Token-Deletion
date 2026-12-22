"""Put the project's domain source roots on sys.path.

Import this first in any motivation script:  ``import _paths``  then
``from robustkv_port import RobustKVDefense`` and ``from model.loaders import load``
resolve regardless of where the script is run from.
"""
import os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for rel in ("kv-compression/src", "attack/src", "."):
    p = os.path.join(ROOT, rel)
    if p not in sys.path:
        sys.path.insert(0, p)
PROJECT_ROOT = ROOT
