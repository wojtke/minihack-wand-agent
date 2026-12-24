"""A shared MiniHack Wand of Death agent."""
import os

# Our matrices are small: several threads would mostly wait for each other and keep other programs from running.
# Works only if numpy and torch are imported after this package.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
