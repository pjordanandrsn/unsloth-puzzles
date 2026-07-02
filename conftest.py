import os
import sys

# Put the repo root on sys.path so `tests/` can `import triton_nf4` (flat layout, no package).
sys.path.insert(0, os.path.dirname(__file__))
