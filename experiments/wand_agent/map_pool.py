"""Generated maps compiled ahead of time, so that training does not wait for the level compiler.

    python -m wand_agent.map_pool --maps 20000 --workers 5 --out runs/map-pool

MiniHack rebuilds its data archive with a shell script for every new map (about 40 ms), and all
parallel games wait for it. Here:
- compile_levels runs NetHack's own level compiler once for many maps (below 1 ms each);
- install writes the same archive as that script with one compiled level (the script can leave old
  bytes of a longer previous level at the end of the level file; NetHack never reads them);
- MapPool holds the first N training maps of a level. The game with seed s plays map s % N with the
  dice of seed s, so a small N gives few maps but still a different game every time.
Evaluation does not use a pool: every evaluation seed has its own map. prepare() compiles the maps of all
evaluation games of a level in one go, which saves about 0.3 s per game on a busy computer.
"""
# // START GENAI — Claude, 24.12.2026
import argparse
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .native import MAP_LEVEL_NAMES

_static = None
_ready = {}   # (level, seed, mirror) -> compiled map, see prepare()


def compile_levels(texts):
    """Compiled levels (bytes) of MiniHack des-file texts whose level is called "mylevel"."""
    from minihack.base import HACKDIR
    with TemporaryDirectory(prefix='wand-lev-') as folder:
        names = [f'm{i}' for i in range(len(texts))]
        for name, text in zip(names, texts):
            if 'MAZE: "mylevel"' not in text:
                raise ValueError('Expected a level called "mylevel"')
            Path(folder, name + '.des').write_text(text.replace('MAZE: "mylevel"', f'MAZE: "{name}"', 1))
        done = subprocess.run([os.path.join(HACKDIR, 'lev_comp'), *(name + '.des' for name in names)],
                              cwd=folder, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f'Level compiler: {done.stderr[-500:]}')
        return [Path(folder, name + '.lev').read_bytes() for name in names]


def prepare(level, seeds, mirror=True):
    """Compile the maps of these games of a generated level now, all in one run of the compiler."""
    from .maps import map_for
    missing = [seed for seed in seeds if (level, seed, mirror) not in _ready]
    if missing:
        done = compile_levels([map_for(level, seed, mirror).to_des() for seed in missing])
        _ready.update({(level, seed, mirror): data for seed, data in zip(missing, done)})


def prepared(level, seed, mirror=True):
    return _ready.get((level, seed, mirror))


def archive(compiled):
    """NetHack's data archive (nhdat) with one compiled level, as built by MiniHack's mh_patch_nhdat.sh."""
    global _static
    if _static is None:
        from minihack.base import LIB_DIR
        _static = [(name, Path(LIB_DIR, name).read_bytes()) for name in ('dungeon', 'quest.dat')]
    files = [('Directory', b''), _static[0], ('mylevel.lev', compiled), _static[1]]
    names = sum(len(name) + 1 for name, _ in files)          # NetHack counts a terminating zero per name
    start = 40 + sum(len(name) + 11 for name, _ in files)    # the header line and one line per file
    lines, offset = [], start
    for name, data in files:
        lines.append(f'n{name} {0 if name == "Directory" else offset:8d}\n')
        offset += len(data)
    head = f'{1:3d} {len(files):8d} {names:8d} {start:8d} {offset:8d}\n' + ''.join(lines)
    return head.encode() + b''.join(data for _, data in files)


def install(env, compiled):
    """Make a MiniHack environment play this compiled level from its next reset on."""
    target = os.path.join(env.unwrapped.nethack._vardir, 'nhdat')
    with open(target + '.new', 'wb') as file:
        file.write(archive(compiled))
    os.replace(target + '.new', target)   # never writes through the link to the installed archive


class MapPool:
    """The first maps of a level, compiled; the files are shared between processes, not copied."""

    def __init__(self, folder, level, mirror=True, count=None):
        stem = Path(folder, level if mirror else level + '-noflip')
        self.ends = np.load(f'{stem}.ends.npy')
        self.data = np.memmap(f'{stem}.lev', np.uint8, 'r')
        self.count = len(self.ends) if count is None else count
        if not 0 < self.count <= len(self.ends):
            raise ValueError(f'{level}: the pool has {len(self.ends)} maps, not {count}')

    def __len__(self):
        return self.count

    def __getitem__(self, seed):
        i = seed % self.count
        return bytes(self.data[self.ends[i - 1] if i else 0:self.ends[i]])


def _build(job):
    from .maps import map_for
    level, seeds, mirror = job
    return compile_levels([map_for(level, seed, mirror).to_des() for seed in seeds])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--maps', type=int, default=20000, help='Maps per level: training seeds 0, 1, ...')
    p.add_argument('--levels', nargs='+', choices=MAP_LEVEL_NAMES, default=list(MAP_LEVEL_NAMES))
    p.add_argument('--mirror-maps', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=Path, default=Path('runs/map-pool'))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for level in a.levels:
            stem = a.out / (level if a.mirror_maps else level + '-noflip')
            if Path(f'{stem}.ends.npy').exists():
                print(f'{level}: already there', flush=True)
                continue
            jobs = [(level, range(i, min(i + 250, a.maps)), a.mirror_maps) for i in range(0, a.maps, 250)]
            ends, total = [], 0
            with open(f'{stem}.lev.part', 'wb') as file:
                for compiled in pool.imap(_build, jobs):
                    for data in compiled:
                        file.write(data)
                        total += len(data)
                        ends.append(total)
            os.replace(f'{stem}.lev.part', f'{stem}.lev')
            np.save(f'{stem}.ends.npy', np.array(ends, np.int64))   # last: its presence means "complete"
            print(f'{level}: {len(ends)} maps, {total / 1e6:.0f} MB, {time.time() - start:.0f} s', flush=True)


if __name__ == '__main__':
    main()
# // END GENAI
