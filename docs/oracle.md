# The oracle: a scripted player for checking which games can be won

Code: [`experiments/wand_agent/solvability.py`](../experiments/wand_agent/solvability.py) (class `Oracle`); reading the game state: [`truth.py`](../experiments/wand_agent/truth.py).

## What it is and what it is not

The oracle is **not an RL agent and is not part of the comparison of agents.** It is a hand-written script with no learning,
and it uses information the policy never gets: at every step it reads the true level state from NetHack's memory.
Its results are therefore not a baseline for the RL agents and do not appear in any win-rate table.

The oracle has one purpose: **a win on a seed proves that this game can be won.** We use it to split the evaluation seeds
into winnable and unwinnable ones (`solvability.py`) and to check whether a game an agent lost could still have been saved
(`recovery.py`). A loss by the oracle proves nothing; it only means this script found no win.

It plays the same, unmodified environment as the agents: the same 11 native inputs (`kljhunby,zf`), the same action limit
and the same rewards. The only difference is knowledge: the oracle sees through walls.

## What it knows

`truth.read_level` reads, at every step, from the NetHack library's memory (the global `level` structure):
- the full terrain map, including walls, floor and the down stairs;
- the wand's position, also inside a wall or out of sight;
- the minotaur's position and its last 4 squares.

Reading only reads memory: it changes neither the game nor its random number generator (checked in the tests).

## How it plays

1. **Get the wand.** It takes the shortest path to the wand (8 directions), avoiding the minotaur's square. Autopickup takes
   the wand when it steps on it.
2. **Lure the minotaur when it blocks the way.** Pro is a single corridor with no branches, so a minotaur standing between
   the player and the wand cannot be passed. The oracle uses the minotaur's movement rule from NetHack's code:
   - the minotaur always knows where the player is;
   - it steps to the neighbouring square closest to the player in a straight line, avoiding its last few squares;
   - behind a wall it stops at the point of its corridor closest to the player.

   So the oracle picks a square on its own side from which this greedy movement takes the minotaur past the wand. It predicts
   this with a simple model (`settle`). It stands there and steps back and forth, because there is no "wait" input and walking
   into a wall uses no game time. Once the minotaur is at least `margin` squares beyond the wand, it runs for the wand.
   Throughout, it keeps at least 3 squares away from the minotaur.
3. **With the wand.** It zaps (`z`, `f`, direction) when the minotaur is on a straight, unobstructed line (vertical,
   horizontal or diagonal) at most 7 squares away. The wand's ray travels 7–13 squares and bounces off walls, so in the
   cautious variant it zaps only when the ray cannot come back at itself. Without a shot it picks the move that gives a shot
   next step, avoiding squares within 2 of the minotaur, which sometimes makes 2 moves in one turn.
4. **Go to the stairs.** After killing the minotaur it takes the shortest path to the down stairs.

## Variants and search

The game is deterministic for a given sequence of inputs, but any change in the order of moves changes how the randomness
plays out later (the minotaur's double moves, hits). So one seed is tried with many variants until one wins:
- `risky`: zap even when the ray may bounce back;
- `jitter`: with this probability, make a random extra move (changes the course of the game);
- `detours`: visit this many random squares before going for the wand;
- `lure_pick`, `margin`: how many of the best lure squares to choose from at random, and how far beyond the wand the minotaur
  must be before the run;
- `spot`: a fixed lure square. `spot_search` tries all sensible squares in turn, in the real game.

`solvability.py` tries up to 400 variants per seed by default. `recovery.py` replays an agent's inputs up to its first sight
of the minotaur and, from that state, tries the variants and the lure-square search.

## How to watch an oracle game

A variant is written as `oracle:key=value,...` and replayed like a checkpoint:

```bash
python -m wand_agent.replay --model oracle:risky=0,jitter=0.05,detours=0,lure_pick=5,margin=3,seed=17 --level Pro --seed 100000024 --out runs/viz/pro-oracle.html
```

In the game viewer, turn on "pełna mapa (prawdziwy stan)" (full map, true state). It shows the whole map and the true wand
and minotaur positions, which are what the oracle bases its decisions on. The chosen input has probability 100% in the panel.

## Limitations

- The strategy is heuristic, and the movement model used for luring ignores the minotaur's random avoidance of its last
  squares. A seed the oracle did not win may still be winnable: on Pro, some seeds were proven winnable only by RL agents.
  The "winnable" verdict counts both sources of proof.
- The oracle's code has changed over time, so variants saved in older reports may now give a different game. The game is
  deterministic only with the same code.
- Reading memory depends on the struct layouts of NLE 1.1. `read_level` checks the result against the screen and raises an
  error when they do not match.
