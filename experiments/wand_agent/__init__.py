"""A shared MiniHack Wand of Death agent."""
import os

# Our matrices are small: several BLAS threads would mostly wait for each other and keep other programs from running.
# Works only if numpy is imported after this package.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
