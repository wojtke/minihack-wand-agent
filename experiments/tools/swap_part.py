"""A learned screen model with some of its parts taken from another one.

    python tools/swap_part.py --model runs/models/easypro-s1.npz --other runs/models/all-s1.npz --parts place --out runs/swapped/x.npz

The model consists of small networks that learn separately: where a monster goes (monster), whether a ray hits (ray), which
unseen squares are floor (place), and so on. Which of them does a planner lack on a kind of map that its model has never seen?
Without --parts: print the names of the parts.
"""
# // START GENAI — Claude, 26.12.2026
import argparse
from pathlib import Path

import numpy as np


def part_of(name):
    """w/place.0.weight -> place; None for what is not learned"""
    return name[2:].split('.')[0] if name.startswith('w/') else None


def parts(model):
    return list(dict.fromkeys(filter(None, map(part_of, model))))


def swap(model, other, chosen):
    """model and other: {name in the file: array}"""
    unknown = set(chosen) - set(parts(model))
    if unknown:
        raise ValueError(f'no such part: {", ".join(sorted(unknown))}; there are {", ".join(parts(model))}')
    if 'message' in chosen and str(model['meta']) != str(other['meta']):
        raise ValueError('The two models number the messages of the game differently, so this part cannot be taken alone')
    return {name: other[name] if part_of(name) in chosen else value for name, value in model.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--other', type=Path)
    p.add_argument('--parts', nargs='+', default=[])
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    model = dict(np.load(a.model, allow_pickle=False))
    if not a.parts:
        print(' '.join(parts(model)))
        return
    if a.out.exists():
        p.error('Output already exists; choose a new --out')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **swap(model, dict(np.load(a.other, allow_pickle=False)), a.parts))


if __name__ == '__main__':
    main()
# // END GENAI
