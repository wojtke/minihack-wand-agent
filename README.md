# MiniHack Wand of Death

One shared agent for four MiniHack tasks, with a short interactive introduction to the environment.

**[Project website](https://wojtke.github.io/minihack-wand-agent/)** — both presentations, a playable game and recorded games of the trained agent. The original NLE engine runs entirely in the browser. No installation or game server is needed.

```text
experiments/   wand_agent/, configs/, checkpoints/, tests/, pyproject.toml, setup.sh
website/       slides, recordings and assets; browser/ contains the engine port and checks
licenses/      full upstream notices
```

## Setup for training

Requires Python 3.11, [uv](https://docs.astral.sh/uv/getting-started/installation/) and native build tools. On macOS:

```sh
xcode-select --install  # only if Command Line Tools are missing
brew install uv bison flex
export PATH="$(brew --prefix bison)/bin:$(brew --prefix flex)/bin:$PATH"
```

On Ubuntu/Debian (Windows: WSL2), install `build-essential bison flex git libncurses-dev` and uv. Tested on Apple Silicon macOS; Linux/WSL is not yet verified.

```sh
git clone https://github.com/wojtke/minihack-wand-agent.git
cd minihack-wand-agent/experiments
./setup.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
python -m wand_agent.play --level Hard --seed 0
```

## Train and evaluate

Run from `experiments/`, with its environment activated:

```sh
python -m wand_agent.train --steps 6000 --out runs/smoke  # installation/learning check
python -m wand_agent.train --out runs/dqn               # fresh policy, 1M actions
python -m wand_agent.evaluate --model runs/dqn/latest.npz --games 100 --out runs/dqn-eval.json
python -m wand_agent.evaluate --games 100 --out runs/included-eval.json
python -m wand_agent.evaluate --model random --games 1000 --out runs/random-eval.json  # baseline
```

`evaluate` and `play` accept a checkpoint path or `random` and use the shared interface in `wand_agent/agents.py`. `wand_agent/vector.py` steps several games in parallel processes for on-policy training.

**PPO** ([wand_agent/ppo.py](experiments/wand_agent/ppo.py), settings in [configs/ppo.json](experiments/configs/ppo.json)) trains one actor-critic on 7 parallel games (one Easy, two of each other level; Easy is a fixed 3-input solution) with clipped updates and GAE. A run writes `config.json`, `episodes.jsonl`, `metrics.jsonl` (entropy, approx. KL, clip fraction, explained variance, losses per update), `summary.json` and checkpoints. `configs/ppo-cartpole.json` checks the learning code on CartPole-v1, where a correct PPO reaches a mean return near 500. `--lstm N` adds memory (an LSTM between the shared trunk and both heads); `configs/ppo-memory.json` is a remember-the-cue task that a policy without memory can only guess (50%) and a working LSTM solves. `--rnd` adds a curiosity bonus (Random Network Distillation): a second critic head learns the bonus, which is logged per update but never used in evaluation. Training-only rewards: `--wand-bonus` (picking up a wand), `--death-penalty`, `--align-bonus` (potential for holding a wand in line with a monster). `--macro` replaces the inputs `z` and `f` by eight "zap in direction d" actions played inside the wrapper (evaluation and play detect such checkpoints by their 17 outputs). `--sil` adds self-imitation of won games; `--init-from` starts from another PPO checkpoint.

```sh
python -m wand_agent.ppo --config configs/ppo-cartpole.json --out runs/ppo-cartpole  # ~20 s
python -m wand_agent.ppo --out runs/ppo                                             # all levels, 10M actions
python -m wand_agent.ppo --levels Easy --envs-per-level 8 --out runs/ppo-easy       # one level
python -m wand_agent.ppo --lstm 128 --out runs/ppo-lstm                             # with memory
python -m wand_agent.ppo --rnd --out runs/ppo-rnd                                   # with curiosity bonus
python -m wand_agent.ppo --config configs/ppo-memory.json --lstm 32 --out runs/memory  # memory check, ~40 s
python -m wand_agent.evaluate --model runs/ppo/latest.npz --games 100 --out runs/ppo-eval.json  # add --sample to draw actions
```

The baseline is **Double DQN**, a **128 × 128 MLP**, uniform replay and equal action budgets across all four levels. [configs/dqn.json](experiments/configs/dqn.json) holds the settings; use `--config`, `--seed 7` or `--no-bonus` for comparisons. Add method implementations to the existing `wand_agent/` package when needed, with their settings in `configs/`; separate output directories keep runs independent.

The policy sees **463 features** from public observations: a local crop, visible monsters, remembered objects/exits, inventory, health, elapsed actions, prompts and previous inputs. This interface-specific encoder has limited memory. It receives no difficulty label, hidden state, route or action mask. Actions are the 11 native inputs `kljhunby,zf`. Success, death and the native horizon end bootstrapping. The only extra reward is **+0.01 per newly visited observed position**, capped at +2 per episode; initial and terminal positions earn no bonus. Evaluation is greedy and uses only native rewards.

Use a separate run directory per method/config/seed and retain the git revision used. Each run saves resolved `config.json`, completed `episodes.jsonl` (seeds, native returns and bonuses), `summary.json` and weights every 50,000 actions/on exit. Progress is printed to stdout; redirect it if you need a console log. Outputs are gitignored and existing run directories are refused. **Weights-only checkpoints cannot resume optimizer/replay state.** Replay uses about 400 MB, plus PyTorch/environments. Training seeds are below 100,000,000; evaluation defaults to 100,000,000 onward. Keep validation and final-test ranges separate and compare multiple training seeds. These are fixed terrains: different seeds do not establish transfer to new maps.

**Generated maps.** `configs/ppo-text-lstm-maps-sil.json` trains on Easy–Pro and ten kinds of generated maps ([wand_agent/maps.py](experiments/wand_agent/maps.py)), a new map every game. Compiling a map during training makes all parallel games wait, so compile them once and pass the folder. [tools/polite_queue.py](experiments/tools/polite_queue.py) runs a list of trainings in the background (macOS), keeps the whole computer under a processor and memory limit, and pauses on battery.

```sh
python -m wand_agent.map_pool --maps 20000 --workers 4 --out runs/map-pool   # once, ~10 min, 240 MB
python -m wand_agent.ppo --config configs/ppo-text-lstm-maps-sil.json --map-pool runs/map-pool --env-workers 4 --out runs/maps-s1
caffeinate -s python tools/polite_queue.py runs/queue.json                  # format: see the file's header
```

## Look ahead: planning, MuZero and learning from the planner

All of this is own code and starts from a trained PPO agent with memory and the 11 native inputs.

**Planning** needs a **model of the screen** ([screen_model.py](experiments/wand_agent/screen_model.py)): small networks learned from the agent's own training games, each for one thing (does a step work, where does a monster go, does a ray hit, what does a hit do ...). It knows only what the player has seen. There are two planners ([planning.py](experiments/wand_agent/planning.py)):

- **Exact play** (`copies=0,solve=1`, the best one, [solver.py](experiments/wand_agent/solver.py)). *Monsters in view:* value iteration over all pairs (square of the player, square of the monster) with the chances of the learned model. *Out of sight:* every hidden monster is a cloud of chances that moves on with the learned model. With the wand in hand or in view the player compares places to wait at; while the wand has not been found, it compares whole walks through the places where it may lie (`hunt=0`: simple rules look for it instead).
- **Rollouts** (`copies=4,horizon=30`), as in Sutton & Barto, chapter 8.10: before a move the agent imagines a few plans (go on as it would, walk to a square, one step, zap), several games for each, with the agent's critic at the end, and starts the best one.

```sh
python -m wand_agent.screen_model --agent runs/x/latest.npz --out runs/models/x.npz        # play 1M moves and learn the model
python -m wand_agent.evaluate --model plan:agent=runs/x/latest.npz,model=runs/models/x.npz,copies=0,solve=1 --levels Arena Peek4 --out runs/plan.json
python tools/compare_evals.py "alone=runs/eval-s*.json" "planning=runs/plan-s*.json"      # tables over training seeds
python tools/watch_planning.py --model plan:agent=runs/x/latest.npz,model=runs/models/x.npz --games Ring@300000003 --out runs/viz/plan.html
python tools/check_imagination.py --model plan:agent=runs/x/latest.npz,model=runs/models/x.npz --levels Pro Ring --out runs/truth.json
```

`watch_planning.py` writes a page that replays games of the planner: every plan with the scores of its imagined games, acted out on the map. `check_imagination.py` lets the agent play alone and compares what the planner imagines for it with what then really happens. [check_physics.py](experiments/tools/check_physics.py) compares the rules that the model has learned (reach of the ray, speed of the minotaur) with real games and with the source of NetHack. [show_decision.py](experiments/tools/show_decision.py) draws one decision for the report.

`model=none` is the agent alone, except that it does not walk in circles, `model=rule` a rule without imagination (walk to a wand in view; after a kill to the stairs), `model=real` copies of the real game with new dice: they know the hidden map, so they are a ceiling and not a fair player. Other settings follow the same way, e.g. `copies=8,horizon=60`.

**MuZero** ([muzero.py](experiments/wand_agent/muzero.py)) learns its model as numbers inside the network instead of a screen, searches in it before every move (Gumbel MuZero, 16 simulations) and learns from the search. [judge_moves.py](experiments/tools/judge_moves.py) compares both models with copies of the real game: which of them knows what one key press leads to? With `--gradient 1` PPO's policy gradient stays next to what the search teaches (`--imitate`: its policy, `--advice`: only what it would change), so that one part can be changed at a time; `--gradient 1 --simulations 0 --imitate 0` is PPO alone. Without `--gradient` and `--limit` it is MuZero as published.

**Learning from the planner** ([apprentice.py](experiments/wand_agent/apprentice.py)): the same idea as in MuZero, with the screen model. The planner plays training games or watches the agent, the network learns what the planner would do, and the result plays without any planning. The planner teaches only the levels where it wins clearly more games than the network. With `--keep` the best of the given agents teaches the others; without it the network has to stay there as it is. A second round starts with a new screen model, learned from the student's own games.

```sh
python -m wand_agent.muzero --init-from runs/x/latest.npz --steps 10000000 --out runs/muzero/x
python -m wand_agent.evaluate --model search:model=runs/muzero/x/latest.npz,simulations=64 --out runs/muzero-64.json
python -m wand_agent.apprentice --agent runs/x/latest.npz --model runs/models/x.npz --keep runs/x/latest.npz --out runs/apprentice/x
```

MuZero plays its first choice by default. `noise=1` draws every input as in training, `simulations=0,noise=1` from the network alone: an agent that hesitates between two good steps may otherwise walk to and fro until the step limit.

**All runs of the report.** [make_queue.py](experiments/tools/make_queue.py) writes the list of all trainings and evaluations, about 290 jobs, and `polite_queue.py` works through it. Each job runs a frozen copy of the code (`git archive <commit> experiments | tar -x -C runs/code-<commit>`), so that later changes cannot touch runs in progress.

```sh
python tools/make_queue.py --code runs/code-<commit>/experiments --planning-code runs/code-<commit>/experiments
caffeinate -s python tools/polite_queue.py runs/queue.json
python tools/report_figures.py --lang pl --out runs/figures          # every figure whose results exist
python tools/report_tables.py trainings                              # also: sides, trials, advice
python tools/compare_evals.py "PPO=runs/control20/easypro-s?/eval.json" "lessons=runs/apprentice-eval/easypro-s?-second-alone.json"
```

`compare_evals.py` gives every difference with a 95% interval from drawing whole games again. [swap_part.py](experiments/tools/swap_part.py) puts one part of a screen model into another one, [untrained_agent.py](experiments/tools/untrained_agent.py) makes the agent with random weights, and [uncounted_wins.py](experiments/tools/uncounted_wins.py) finds the wins that MiniHack does not count: on Easy it reads only the last message of a turn, and "The death ray bounces!" can hide the kill. [known_maps.py](experiments/tools/known_maps.py) lets an agent play its own training maps again with new dice: with 10 maps of every kind it wins about 21 points more there than on new maps, with 1000 only 2.

**A test set.** `evaluate` plays any MiniHack des-file, any environment by its name, and any list of seeds. `safe=1` lets the planner go on as the agent on a map that it cannot handle and counts such cases (`planner.failed` in the output). A seed means the same as in `MiniHack(seeds=[...])`, that is `env.seed(s, s, reseed=False)`; `env.reset(seed=s)` alone does not seed the game in this version of NLE.

```sh
MODEL=plan:agent=runs/x/latest.npz,model=runs/models/x.npz,copies=0,solve=1,safe=1
python -m wand_agent.evaluate --model $MODEL --level-files tests/*.des --horizon 400 --games 20 --out runs/test-files.json
python -m wand_agent.evaluate --model $MODEL --levels Hard Pro --seeds seeds.txt --out runs/test-seeds.json
python -m wand_agent.evaluate --model $MODEL --levels MiniHack-WoD-Pro-Full-v0 --seeds 1 2 3 --out runs/test-names.json
```

## Watch games and training runs

Three commands write self-contained HTML pages in the style of the website (no server, no network; open the file in a browser). The pages are in Polish by default; add `--lang en` (also to `solvability`) for English. Run from `experiments/`:

```sh
python -m wand_agent.replay --model runs/ppo/latest.npz --level Pro --seed 100000003 --out runs/viz/pro.html
python -m wand_agent.replay --model runs/ppo/step-*.npz runs/ppo/latest.npz --level Hard --seed 100000006 --out runs/viz/hard-steps.html
python -m wand_agent.inspect_games --model runs/ppo/latest.npz --level Pro --games 100 --out runs/viz/pro-games.html
python -m wand_agent.training_report runs/ppo-s1 runs/ppo-s2 runs/ppo-s3 --out runs/viz/train.html
```

- **`replay`** plays one game and shows it step by step: the map in MiniHack tiles (or ASCII) with the recent path or a visit heatmap, the chosen action and the full action distribution, critic values (both heads with `--rnd`), policy entropy, game messages and marks for "wand seen", "wand picked up", "minotaur seen" and "zap while holding the wand". Several `--model` paths play the same seed and the page switches between them, e.g. checkpoints from one run. Greedy games are the games `evaluate` plays for that seed. With `--sample`, the generator is seeded by the game seed, so a sampled game is repeatable on its own but differs from `evaluate --sample`, which shares one generator across a level. `--json` also saves the recorded game. DQN checkpoints show Q-values; `random` works too.
- **`inspect_games`** plays `--games` evaluation seeds in `--workers` processes (default 2) and reports the event funnel, how games ended, the stage where each lost game stopped, and a coverage map over all games: share of games that visited each square, where the wand was first seen and where games ended. A few lost games from different stages (`--examples`) are embedded with the step-by-step viewer; the table gives a `replay` command for the others. The coverage map is most useful on Hard and Pro, whose layout is fixed.
- **`on_item`**: a PPO checkpoint trained with the extra "object under the player" input (464 inputs) is recognised from the checkpoint, and `replay` and `inspect_games` feed it that input; `--on-item` forces it. The viewer then also shows when that input was 1.
- **`training_report`** reads `episodes.jsonl` and `metrics.jsonl`. It plots win rate and ending (win, death, action limit) over the last `--window` training games per level, mean game length, and PPO statistics (entropy, explained variance, KL, clip fraction, value loss, RND bonus, SIL). Runs whose names differ only in a final `-sN` are grouped as seeds (mean and min–max range). The table shows the configuration settings that differ between runs, the step at which each level first reached a threshold, and evaluation wins from a sibling `<run>-eval.json`. Training games use the sampled policy and training seeds, so these rates are not evaluation results.
- **Full map** (`pełna mapa` in the viewer): `replay` and `inspect_games` also record the true level state, read from NetHack's memory by [truth.py](experiments/wand_agent/truth.py) (analysis only; the policy never gets it and the game is unchanged). The toggle draws the whole map, dims squares the agent has not seen, and circles the true wand and minotaur positions.

## Which games can be won

Some evaluation seeds cannot be won. On **Hard** the wand area of the task (`fillrect (1,1)-(5,5)`) includes the room's bottom wall, so in about 1 game in 6 the wand lies in the wall and cannot be picked up; the awake minotaur then blocks the only corridor. On **Pro** the wand can lie behind the minotaur in the maze. The task is left unchanged so results stay comparable; [solvability.py](experiments/wand_agent/solvability.py) only classifies seeds:

```sh
python -m wand_agent.solvability --levels Hard Pro --games 200 --out runs/eval/wygrywalnosc.json \
    --eval runs/training/*/*/eval*.json --html runs/viz/wygrywalnosc/index.html
python -m wand_agent.inspect_games --model runs/ppo/latest.npz --level Pro --solvability runs/eval/wygrywalnosc.json --out runs/viz/pro-games.html
python -m wand_agent.replay --model oracle:risky=0,jitter=0.15,detours=1,seed=381 --level Pro --seed 100000002 --out runs/viz/pro-oracle.html
```

For each seed it reads the starting position (wand in a wall? does the minotaur's square cut every path to the wand?) and lets an **oracle** ([docs/oracle.md](docs/oracle.md)), a scripted player that knows the true positions and is not part of the comparison of RL agents, try up to `--attempts` variants (zap rules, random timing, detours that lure the minotaur away). A seed is **winnable** when the oracle or any agent in `--eval` won it (a proof); otherwise it is *unwinnable: wand in wall* or *likely unwinnable* (evidence, not proof). With `--eval` every run also gets its win rate on winnable seeds. `--solvability` adds a "winnable?" column and a "wins among winnable" tile to `inspect_games`. [recovery.py](experiments/wand_agent/recovery.py) replays each lost evaluation game of a checkpoint up to the first screen showing the minotaur and lets the oracle try to win from that exact state.

## Included checkpoint

[shared-best.npz](experiments/checkpoints/shared-best.npz) contains six NumPy arrays, loaded without pickle. It comes from **3,670,016 actions in an earlier multi-stage training procedure** with modified rewards, replay and exploration. **This starter does not reproduce that lineage; its default training configuration has only been smoke-tested.** The same weights are used on every level.

| Level | Historical wins / 1,000 games | Historical seeds (inclusive) |
|---|---:|---|
| Easy | 1,000 | 910000000–910000999 |
| Medium | 998 | 910010000–910010999 |
| Hard | 803 | 910020000–910020999 |
| Pro | 0 | 910030000–910030999 |

[Checkpoint metadata](experiments/checkpoints/shared-best.json) records hashes and historical results. A separate [20-game-per-level export check](experiments/checkpoints/export-validation.json), starting at seed 210000000, gave 20/20/12/0 wins; original/exported inference matched over 5,332 transitions. **Pro remains unsolved.** The Easy/Medium/Hard videos show complete wins; Pro shows only the first 60 actions. Recordings are accelerated/cropped. The random-agent clips on slide 3 come from [experiments/tools/record_random.py](experiments/tools/record_random.py) (uniform over the 11 inputs, seeds fixed in advance); seeds and outcomes are in [website/assets/random-recordings.json](website/assets/random-recordings.json). Full-map illustrations are presentation-only and are not given to the policy or player.

## Website and browser engine

From the repository root, Python **3.11.8+** is sufficient to assemble a local copy:

```sh
python3 website/browser/build.py
python3 -m http.server 8000 --directory .build/site
# Open http://localhost:8000/presentation-1.html#3 (home page: http://localhost:8000/)
```

The build downloads a versioned engine bundle, verifies its SHA-256 and per-file manifest, and combines it with the tracked website sources. The [Pages workflow](.github/workflows/pages.yml) does the same. Generated files stay in `.build/`; the release pinned in [source.json](website/browser/source.json) must remain available. Serving `website/` directly is insufficient. During play, all engine/data files come from the same static site; no backend or external game API is used.

On slide 3: **WASD + Q/E/Z/C** move/aim, **P** picks up, **R** uses a wand, **F** selects/fires, **Space** restarts the same seed. Hints are optional; each restart replaces the Web Worker and resets the native engine.

To rebuild the engine, first run `experiments/setup.sh`, install/activate [Emscripten 4.0.10](https://emscripten.org/docs/getting_started/downloads.html), then run from the repository root:

```sh
source experiments/.venv/bin/activate
python website/browser/build.py --rebuild
python website/browser/native-traces.py
node website/browser/check-parity.cjs
# Optional UI/pixel checks: install Playwright and its browsers, serve .build/site, then:
PRESENTATION_URL=http://localhost:8000/presentation-1.html node website/browser/check-ui.mjs
```

Rebuilding/parity needs the experiments environment because it uses MiniHack's data, renderer and reference policy; ordinary assembly/Pages does not. A rebuild creates `.build/browser-engine.tar.gz` and prints its checksum. Publish it as a new release asset and update `source.json` before deploying engine changes. The native oracle covers 28 games / 8,350 actions / 8,378 states; browser checks cover all levels, controls, restarts, failure recovery and rendered pixels. This is tested-trajectory parity, not proof for every possible game.

## Sources and licenses

Original agent/presentation code and weights: [MIT](LICENSE). The **engine, C port and NLE-derived runtime wrapper** use the [NetHack General Public License](licenses/NetHack.txt). Complete modified engine source, notices and rebuild instructions are distributed at [engine/source.tar.gz](https://wojtke.github.io/minihack-wand-agent/engine/source.tar.gz) alongside the executable. This is an unofficial modified distribution, not affiliated with upstream authors.

Port changes dated **2026-10-17**: native context switching replaced by Emscripten fibers/Asyncify; two C declarations corrected (`set_random`, `nle_xputs`); C observation bridge/CMake build added with Node-hosted utilities and local-path stripping; level/quest archives rebuilt for wasm32 (dungeon version header converted from five 64-bit to five 32-bit words); Python reset/prompt/reward/termination rules translated into `runtime.mjs`. **2026-10-18**: source layout and release packaging reorganized. Gameplay, maps, RNG, actions and rewards are unchanged.

- **MiniHack**, Facebook, Inc. and affiliates: [pinned source](https://github.com/facebookresearch/minihack/tree/09eaa7ee45c567850668d3743d7fe1853917d98f), [Apache 2.0](licenses/MiniHack-Apache-2.0.txt). Task descriptions, renderer and tile artwork come from MiniHack; screenshots, icons and the tile atlas retain upstream terms.
- **NLE/NetHack**: [NLE 1.1.0 source](https://github.com/NetHack-LE/nle/tree/v1.1.0). Bundled **bzip2**, Julian R Seward ([license](licenses/bzip2.txt)); **libtmt**, Rob King ([BSD notice](licenses/libtmt.txt)); **Emscripten** ([license](licenses/Emscripten.txt)); compiled **LLVM** libraries ([license](licenses/LLVM.txt)) and **musl** ([notices](licenses/musl.txt)). Other installed Python dependencies retain their own licenses.
- Environment references: [MiniHack tasks](https://minihack.readthedocs.io/en/stable/envs/skills/wod.html), [pinned task definitions](https://github.com/facebookresearch/minihack/blob/09eaa7ee45c567850668d3743d7fe1853917d98f/minihack/envs/skills_wod.py), [NLE time penalty](https://github.com/NetHack-LE/nle/blob/v1.1.0/nle/env/tasks.py). Text and code were prepared with AI assistance.
