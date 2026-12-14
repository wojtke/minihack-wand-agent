"""Easy, Medium and Hard of MiniHack's Wand of Death, mirrored left-right.

The original levels always start the player on the left and put the minotaur and the
goal on the right. These copies are the same levels flipped, with everything else kept:
map, start, wand, minotaur, goal, autopickup, rewards, horizons and the restricted action
set of the "-Restricted" variants (also Hard's start area that reaches into the wall).
They test whether an agent learned the task or only "walk right" (evaluation only).
Registered as MiniHack-WoD-{Easy,Medium,Hard}Mirror-Restricted-v0.
"""
from minihack import LevelGenerator, MiniHackSkill, RewardManager
from minihack.envs import register
from nle import nethack

ACTIONS = tuple(nethack.CompassDirection) + (nethack.Command.PICKUP, nethack.Command.ZAP, nethack.Command.FIRE)


def flip(map_text):
    """The map text mirrored left-right; returns it and its width (x -> width - 1 - x)."""
    rows = [r for r in map_text.split('\n') if r]
    width = max(map(len, rows))
    return '\n' + '\n'.join(r.ljust(width)[::-1] for r in rows) + '\n', width


EASY, EASY_W = flip("""
|----------
|.........+
|----------
""")
MEDIUM, MEDIUM_W = flip("""
|---------------------------|
|...........................|
|---------------------------|
""")
HARD, HARD_W = flip("""
|---------------------------|
|...........................|
|.....|---------------------|
|.....|
|.....|
|-----|
""")


class EasyMirror(MiniHackSkill):
    def __init__(self, *args, **kwargs):
        x = lambda v: EASY_W - 1 - v  # noqa: E731
        lvl_gen = LevelGenerator(map=EASY, lit=True)
        lvl_gen.set_start_pos((x(1), 1))
        kwargs["autopickup"] = kwargs.pop("autopickup", True)
        kwargs["max_episode_steps"] = kwargs.pop("max_episode_steps", 50)
        lvl_gen.add_object(name="death", symbol="/", cursestate="blessed", place=(x(1), 1))
        lvl_gen.add_monster("minotaur", args=("asleep",), place=(x(9), 1))
        rwrd_mngr = RewardManager()
        rwrd_mngr.add_kill_event("minotaur")
        kwargs["actions"] = ACTIONS
        super().__init__(*args, des_file=lvl_gen.get_des(), reward_manager=rwrd_mngr, **kwargs)


class MediumMirror(MiniHackSkill):
    def __init__(self, *args, **kwargs):
        x = lambda v: MEDIUM_W - 1 - v  # noqa: E731
        lvl_gen = LevelGenerator(map=MEDIUM, lit=True)
        lvl_gen.set_start_pos((x(1), 1))
        lvl_gen.add_goal_pos((x(27), 1))
        lvl_gen.add_object(name="death", symbol="/", cursestate="blessed", place=(x(2), 1))
        lvl_gen.add_monster("minotaur", args=("asleep",), place=(x(26), 1))
        kwargs["max_episode_steps"] = kwargs.pop("max_episode_steps", 150)
        kwargs["actions"] = ACTIONS
        super().__init__(*args, des_file=lvl_gen.get_des(), **kwargs)


class HardMirror(MiniHackSkill):
    def __init__(self, *args, **kwargs):
        x = lambda v: HARD_W - 1 - v  # noqa: E731
        lvl_gen = LevelGenerator(map=HARD, lit=True)
        lvl_gen.set_start_rect((x(5), 1), (x(1), 5))
        lvl_gen.add_goal_pos((x(27), 1))
        lvl_gen.set_area_variable("$safe_room", "fillrect", x(5), 1, x(1), 5)
        lvl_gen.add_object_area("$safe_room", name="death", symbol="/", cursestate="blessed")
        lvl_gen.add_monster("minotaur", place=(x(26), 1))
        kwargs["max_episode_steps"] = kwargs.pop("max_episode_steps", 400)
        kwargs["actions"] = ACTIONS
        super().__init__(*args, des_file=lvl_gen.get_des(), **kwargs)


for _name, _cls in (("Easy", EasyMirror), ("Medium", MediumMirror), ("Hard", HardMirror)):
    register(id=f"MiniHack-WoD-{_name}Mirror-Restricted-v0", entry_point=f"{__name__}:{_cls.__name__}")
