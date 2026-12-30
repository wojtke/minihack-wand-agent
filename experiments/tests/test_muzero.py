"""MuZero: the search on games with known answers, the numpy copy of the network, and learning."""
# // START GENAI — Claude, 24.12.2026
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

from wand_agent.agents import load_agent
from wand_agent.muzero import (DEFAULTS, Fast, Lessons, MuZeroAgent, MuZeroNet, completed, deal, draw, load, losses, save, search,
                               step, teach_model, train, visit_plan)
from wand_agent.ppo import DEFAULTS as TASK
from wand_agent.ppo import ActorCritic, make_envs

ROOT = Path(__file__).resolve().parents[1]


class KnownGame:
    """A perfect model of a tiny game, in the interface of Fast.imagine: position e in a corridor 0..4, inputs
    0 = left, 1 = right, 2 = stay. Reaching 4 pays 1 and ends the game; reaching 0 pays -1 and ends it.
    The policy and the value it returns know nothing (all equal, 0), so only the search can find the way."""

    def imagine(self, e, h, c, action):
        place = e[:, 0] + np.array([-1, 1, 0])[action]
        reward = np.where(place == 4, 1.0, np.where(place == 0, -1.0, 0.0))
        over = (place == 4) | (place == 0)
        n = len(place)
        return (place[:, None], h, c), reward, 1.0 - over, np.zeros((n, 3)), np.zeros(n)


def small_net(seed=0, obs_dim=6, actions=4):
    torch.manual_seed(seed)
    return MuZeroNet(ActorCritic(obs_dim, actions, (16, 16), 'relu', True, 8, 2), 32)


class SearchTests(unittest.TestCase):
    def look(self, place, simulations, **options):
        start = np.array(place, float)[:, None]
        n = len(place)
        blank = np.zeros((n, 1))
        return search(KnownGame(), (start, blank, blank), np.zeros((n, 3)), np.zeros(n), simulations,
                      np.random.default_rng(0), noise=0.0, **options)

    def test_visit_plan_is_sequential_halving(self):
        self.assertEqual(visit_plan(4, 8), [0, 0, 0, 0, 1, 1, 2, 2])
        self.assertEqual(visit_plan(1, 3), [0, 1, 2])
        self.assertEqual(len(visit_plan(8, 16)), 16)

    def test_finds_rewards_one_and_three_steps_ahead(self):
        action, policy, value = self.look([3, 1, 2], 60)
        self.assertEqual(action[0], 1)          # one step from the prize
        self.assertNotEqual(action[1], 0)       # one step from the loss
        self.assertEqual(action[2], 1)          # two steps from both: right is better
        np.testing.assert_allclose(policy.sum(1), 1)
        self.assertEqual(policy[0].argmax(), 1)   # staying first also reaches the prize, only later
        self.assertLess(policy[0, 0], 0.1)
        self.assertGreater(value[0], value[1])

    def test_the_search_changes_the_policy_only_within_the_limit(self):
        free, bound = (self.look([3, 1], 60, trust=1.0, limit=limit) for limit in (0.0, 0.5))
        np.testing.assert_array_equal(free[0], bound[0])                      # the same input is best
        self.assertGreater((free[1].max(1) / free[1].min(1)).min(), 100)
        self.assertTrue((bound[1].max(1) / bound[1].min(1) <= np.exp(1.0) + 1e-9).all())
        self.assertEqual(bound[1][0].argmax(), 1)
        # Within the imagination there is no limit: the way through several situations is searched as well as without it.
        self.assertGreater(self.look([2], 60, trust=1.0, limit=0.01)[2][0], 0.5 * self.look([2], 60, trust=1.0)[2][0])
        self.assertEqual(self.look([2], 60, trust=1.0, limit=0.01)[1][0].argmax(), 1)

    def test_rescaled_values_make_small_differences_as_loud_as_large_ones(self):
        """The same game with prizes a hundred times smaller: as published the search is as sure as before, without rescaling it hardly
        changes the policy."""
        class Quiet(KnownGame):
            def imagine(self, *args):
                state, reward, *rest = super().imagine(*args)
                return (state, reward / 100, *rest)
        start, blank = np.array([[3.]]), np.zeros((1, 1))
        policy = lambda game, rescale: search(game, (start, blank, blank), np.zeros((1, 3)), np.zeros(1), 30, np.random.default_rng(0),
                                              noise=0.0, rescale=rescale)[1][0]
        np.testing.assert_allclose(policy(KnownGame(), 1), policy(Quiet(), 1), atol=0.02)
        self.assertGreater(policy(Quiet(), 1).max(), 0.6)
        self.assertLess(policy(Quiet(), 0).max(), 0.4)
        self.assertEqual(policy(Quiet(), 1).argmax(), 1)

    def test_no_simulations_returns_the_policy(self):
        logits = np.log([[0.2, 0.5, 0.3]])
        action, policy, value = search(None, (np.zeros((1, 1)),) * 3, logits, np.array([0.7]), 0, None, noise=0.0)
        self.assertEqual(action[0], 1)
        np.testing.assert_allclose(policy, [[0.2, 0.5, 0.3]])
        self.assertEqual(value[0], 0.7)

    def test_games_in_a_batch_do_not_influence_each_other(self):
        together = self.look([3, 1, 2, 3], 16)
        for i, place in enumerate([3, 1, 2, 3]):
            alone = self.look([place], 16)
            for a, b in zip(together, alone):
                np.testing.assert_allclose(a[i], b[0])

    def test_inputs_never_tried_get_a_mixed_value(self):
        q = completed(np.array([[1.0, 0.0]]), np.array([[3, 0]]), np.array([[0.5, 0.5]]), np.array([0.2]))
        np.testing.assert_allclose(q, [[1.0, (0.2 + 3 * 1.0) / 4]])


class NetworkTests(unittest.TestCase):
    def test_numpy_copy_equals_the_network(self):
        net, rng = small_net(), np.random.default_rng(0)
        fast = Fast(net)
        obs, h, c = (rng.normal(size=(5, d)).astype(np.float32) for d in (6, 8, 8))
        state, logits, value = fast.observe(obs, h, c)
        action = rng.integers(4, size=5)
        after, reward, on, logits2, value2 = fast.imagine(*state, action)
        with torch.no_grad():
            t = torch.from_numpy
            e, hs, cs = net.observe(t(obs)[None], (t(h)[None], t(c)[None]), torch.zeros(1, 5, dtype=torch.bool))
            z, v = net.predict(hs[0])
            e2, h2, c2, r2, end = net.imagine(e[0], hs[0], cs[0], t(action))
            z2, v2 = net.predict(h2)
        for a, b in ((state[0], e[0]), (state[1], hs[0]), (state[2], cs[0]), (logits, z), (value, v), (after[0], e2),
                     (after[1], h2), (after[2], c2), (reward, r2), (on, torch.sigmoid(-end)), (logits2, z2), (value2, v2)):
            np.testing.assert_allclose(a, b.numpy(), atol=2e-5)

    def test_checkpoint_round_trip_and_agent_without_search_plays_like_ppo(self):
        torch.manual_seed(0)
        from wand_agent.agents import PPOAgent
        from wand_agent.features import obs_dim
        net = MuZeroNet(ActorCritic(obs_dim(text=True), 11, (16, 16), 'relu', True, 8, 2), 32)
        with tempfile.TemporaryDirectory() as folder:
            save(net, Path(folder, 'm.npz'))
            again = load(Path(folder, 'm.npz'))
            self.assertIsInstance(load_agent(Path(folder, 'm.npz')), MuZeroAgent)
        for a, b in zip(net.state_dict().values(), again.state_dict().values()):
            torch.testing.assert_close(a, b)
        plain, ppo = MuZeroAgent(again, simulations=0), PPOAgent(net.agent)
        self.assertTrue(plain.text)
        rng = np.random.default_rng(0)
        for _ in range(20):
            obs = rng.normal(size=obs_dim(text=True)).astype(np.float32)
            self.assertEqual(plain.act(obs), ppo.act(obs))

    def test_with_noise_the_agent_draws_from_its_policy(self):
        torch.manual_seed(0)
        from wand_agent.features import obs_dim
        net = MuZeroNet(ActorCritic(obs_dim(text=True), 11, (16, 16), 'relu', True, 8, 2), 32)
        obs = np.random.default_rng(0).normal(size=obs_dim(text=True)).astype(np.float32)
        agent = MuZeroAgent(net, simulations=0, noise=1, seed=1)
        _, logits, _ = agent.fast.observe(obs[None], agent.h, agent.c)
        wanted = np.exp(logits[0] - logits[0].max())
        wanted /= wanted.sum()
        counts = np.zeros(11)
        for _ in range(4000):
            agent.reset()
            counts[agent.act(obs)] += 1
        np.testing.assert_allclose(counts / 4000, wanted, atol=0.035)
        searching = MuZeroAgent(net, simulations=8, noise=1, seed=1)
        moves = set()
        for _ in range(100):
            searching.reset()
            moves.add(searching.act(obs))
        self.assertGreater(len(moves), 3)   # different inputs in the same situation


class LearningTests(unittest.TestCase):
    def test_model_learns_rewards_and_the_end_of_the_game(self):
        """A made-up game: input 2 pays 1, input 3 ends the game."""
        rng = np.random.default_rng(0)
        net = small_net()
        steps, n = 32, 8
        t = torch.from_numpy
        actions = rng.integers(4, size=(steps, n))
        ends = actions == 3
        roll = dict(obs=t(rng.normal(size=(steps, n, 6)).astype(np.float32)), first=t(np.vstack([np.ones((1, n), bool), ends[:-1]])),
                    actions=t(actions), rewards=t((actions == 2).astype(np.float32)), ends=t(ends),
                    policy=torch.full((steps, n, 4), 0.25), log_p=torch.full((steps, n), 0.25).log(), returns=torch.zeros(steps, n),
                    advantages=torch.zeros(steps, n), state=(torch.zeros(n, 8), torch.zeros(n, 8)))
        optimizer = torch.optim.Adam(net.parameters(), 3e-3)
        c, everything = dict(unroll=4, unroll_share=1.0, rng=rng, gradient=0, imitate=1.0, entropy=0.0, shared=1, max_grad_norm=1.0), [(0, i) for i in range(n)]
        first = {k: float(v) for k, v in losses(net, draw([roll], everything), c).items()}
        for _ in range(150):
            out = losses(net, draw([roll], everything), c)
            step(net, optimizer, out, c)
        self.assertLess(float(out['reward']), 0.2 * first['reward'])
        self.assertLess(float(out['end']), 0.2 * first['end'])

    def test_model_learns_from_stored_games_and_leaves_the_agent_alone(self):
        """The made-up game again: input 2 pays 1, input 3 ends the game."""
        rng, net, lessons, t = np.random.default_rng(0), small_net(), Lessons(), torch.from_numpy
        for _ in range(6):
            actions = rng.integers(4, size=(32, 8))
            ends = actions == 3
            lessons.add(net, dict(obs=t(rng.normal(size=(32, 8, 6)).astype(np.float32)), first=t(np.vstack([np.ones((1, 8), bool), ends[:-1]])),
                                  actions=t(actions), rewards=t((actions == 2).astype(np.float32)), ends=t(ends),
                                  state=(torch.zeros(8, 8), torch.zeros(8, 8))))
        lessons.finish()
        self.assertEqual(lessons.arrays[0].shape[:2], (32, 48))
        c, agent = dict(unroll=4, max_grad_norm=1.0), {k: v.clone() for k, v in net.agent.state_dict().items()}
        before = teach_model(net, lessons, 1, c, rng, batch=64)
        after = teach_model(net, lessons, 900, c, rng, batch=64)
        self.assertLess(after['reward'], 0.2 * before['reward'])
        self.assertLess(after['end'], 0.2 * before['end'])
        for name, value in net.agent.state_dict().items():
            self.assertTrue(torch.equal(value, agent[name]), name)
        self.assertTrue(all(q.grad is None for q in net.agent.parameters()))

    def test_the_policy_gradient_learns_what_the_search_does_not_know(self):
        """Input 2 brought more than expected, input 1 less; the search found all inputs equal."""
        steps, n, t = 32, 8, torch.from_numpy
        chances = {}
        for gradient in (0, 1):
            rng, net = np.random.default_rng(0), small_net()
            actions = rng.integers(4, size=(steps, n))
            roll = dict(obs=t(rng.normal(size=(steps, n, 6)).astype(np.float32)), first=torch.zeros(steps, n, dtype=torch.bool),
                        actions=t(actions), rewards=torch.zeros(steps, n), ends=torch.zeros(steps, n, dtype=torch.bool),
                        policy=torch.full((steps, n, 4), 0.25), log_p=torch.full((steps, n), 0.25).log(), returns=torch.zeros(steps, n),
                        advantages=t(np.select([actions == 2, actions == 1], [1., -1.], 0.).astype(np.float32)),
                        state=(torch.zeros(n, 8), torch.zeros(n, 8)))
            c = dict(unroll=4, unroll_share=1.0, rng=rng, gradient=gradient, clip_coef=0.2, imitate=1.0, entropy=0.01, shared=1, max_grad_norm=1.0)
            optimizer = torch.optim.Adam(net.parameters(), 3e-3)
            for _ in range(60):
                out = losses(net, draw([roll], [(0, i) for i in range(n)]), c)
                self.assertEqual('gradient' in out, bool(gradient))
                step(net, optimizer, out, c)
            with torch.no_grad():
                _, h, _ = net.observe(roll['obs'], tuple(x[None] for x in roll['state']), roll['first'])
                chances[gradient] = net.predict(h)[0].softmax(-1).mean((0, 1))
        self.assertLess(float((chances[0] - 0.25).abs().max()), 0.03)
        self.assertGreater(float(chances[1][2]), 0.27)
        self.assertLess(float(chances[1][1]), 0.23)
        self.assertLess(float(chances[1][2]), 0.35)   # clipped: one batch moves the policy only so far

    def test_advice_teaches_only_what_the_search_would_change(self):
        """The policy has learned something since it played. Imitation pulls it back to what the search saw, advice does not."""
        steps, n, t = 32, 8, torch.from_numpy
        rng = np.random.default_rng(0)
        roll = dict(obs=t(rng.normal(size=(steps, n, 6)).astype(np.float32)), first=torch.zeros(steps, n, dtype=torch.bool),
                    actions=t(rng.integers(4, size=(steps, n))), rewards=torch.zeros(steps, n), ends=torch.zeros(steps, n, dtype=torch.bool),
                    log_p=torch.zeros(steps, n), returns=torch.zeros(steps, n), advantages=torch.zeros(steps, n),
                    state=(torch.zeros(n, 8), torch.zeros(n, 8)))
        net = small_net()
        with torch.no_grad():       # the policy is uniform now
            net.agent.actor.weight.zero_(), net.agent.actor.bias.zero_()
        weights = {name: value.clone() for name, value in net.state_dict().items()}
        after = {}
        for found in ('the same', 'input 3'):
            was, better = ((torch.full((4,), 0.25), torch.tensor([0., 0., 0., 0.5])) if found == 'input 3' else
                           (torch.tensor([0.4, 0.2, 0.2, 0.2]), torch.zeros(4)))
            roll.update(own=was.log().expand(steps, n, 4), policy=(was.log() + better).softmax(-1).expand(steps, n, 4))
            for way in ('advice', 'imitate', 'not clipped'):
                net.load_state_dict(weights)
                c = dict(unroll=4, unroll_share=1.0, rng=rng, gradient=0, clip_coef=100. if way == 'not clipped' else 0.2, imitate=float(way == 'imitate'),
                         advice=float(way != 'imitate'), entropy=0., shared=0, max_grad_norm=1.0)
                optimizer = torch.optim.Adam(net.agent.parameters(), 3e-3)
                for _ in range(80):
                    out = losses(net, draw([roll], [(0, i) for i in range(n)]), c)
                    step(net, optimizer, out, c)
                with torch.no_grad():
                    _, h, _ = net.observe(roll['obs'], tuple(x[None] for x in roll['state']), roll['first'])
                    after[found, way] = net.predict(h)[0].softmax(-1).mean((0, 1))
        self.assertLess(float((after['the same', 'advice'] - 0.25).abs().max()), 1e-4)
        self.assertGreater(float(after['the same', 'imitate'][0]), 0.35)
        self.assertGreater(float(after['input 3', 'advice'][3]), 0.26)
        self.assertLess(float(after['input 3', 'advice'][3]), float(after['input 3', 'not clipped'][3]) - 0.2)
        self.assertLess(float(after['input 3', 'advice'][0]), 0.25)
        for limits, learned in ((dict(advice_from=0.2), True), (dict(advice_to=0.2), False), (dict(advice_from=0.3), False)):   # its size is 0.217
            net.load_state_dict(weights)
            c = dict(unroll=4, unroll_share=1.0, rng=rng, gradient=0, clip_coef=0.2, imitate=0., advice=1., entropy=0., shared=0, max_grad_norm=1.0, **limits)
            optimizer = torch.optim.Adam(net.agent.parameters(), 3e-3)
            for _ in range(20):
                step(net, optimizer, losses(net, draw([roll], [(0, i) for i in range(n)]), c), c)
            with torch.no_grad():
                _, h, _ = net.observe(roll['obs'], tuple(x[None] for x in roll['state']), roll['first'])
                self.assertEqual(float(net.predict(h)[0].softmax(-1).mean((0, 1))[3]) > 0.255, learned, limits)

    def test_the_model_can_learn_without_changing_the_agent(self):
        steps, n, t = 16, 8, torch.from_numpy
        rng = np.random.default_rng(0)
        roll = dict(obs=t(rng.normal(size=(steps, n, 6)).astype(np.float32)), first=torch.zeros(steps, n, dtype=torch.bool),
                    actions=t(rng.integers(4, size=(steps, n))), ends=torch.zeros(steps, n, dtype=torch.bool),
                    policy=torch.full((steps, n, 4), 0.25), log_p=torch.zeros(steps, n), returns=t(rng.normal(size=(steps, n)).astype(np.float32)),
                    advantages=torch.zeros(steps, n), state=(torch.zeros(n, 8), torch.zeros(n, 8)))
        agents, models = {}, {}
        for shared in (0, 1):
            for reward in (0., 3.):   # only the model learns from the rewards
                net, c = small_net(), dict(unroll=4, unroll_share=1.0, rng=np.random.default_rng(1), gradient=0, imitate=1.0, entropy=0.0, shared=shared, max_grad_norm=0.5)
                optimizer = torch.optim.SGD(net.parameters(), 0.1)
                batch = draw([{**roll, 'rewards': torch.full((steps, n), reward)}], [(0, i) for i in range(n)])
                for _ in range(3):   # the reward layer starts at zero: at first it sends nothing back
                    step(net, optimizer, losses(net, batch, c), c)
                agents[shared, reward] = torch.cat([p.detach().ravel() for p in net.agent.parameters()])
                models[shared, reward] = torch.cat([p.detach().ravel() for p in net.model_parameters()])
        self.assertTrue(torch.equal(agents[0, 0.], agents[0, 3.]))
        self.assertFalse(torch.equal(agents[1, 0.], agents[1, 3.]))
        self.assertFalse(torch.equal(models[0, 0.], models[0, 3.]))
        start = small_net()
        self.assertFalse(torch.equal(agents[0, 0.], torch.cat([p.detach().ravel() for p in start.agent.parameters()])))   # it learns its value
        self.assertTrue(all(torch.isfinite(x).all() for x in (*agents.values(), *models.values())))
        c.update(imitate=0.0, shared=0)   # only the value learns: no gradient for the policy at all, which must not be an error
        step(net, optimizer, losses(net, batch, c), c)

    def test_games_are_dealt_like_cards(self):
        rng = np.random.default_rng(0)
        picks = [pick for part in deal(1, 28, 7, 16, rng) for pick in part]
        self.assertEqual(sorted(picks), sorted([(0, i) for i in range(28)] * 4))   # four epochs of PPO
        self.assertEqual([len(set(part)) for part in deal(3, 4, 5, 6, rng)], [5] * 6)
        self.assertEqual(len({p for part in deal(3, 4, 4, 3, rng) for p in part}), 12)
        self.assertEqual(list(deal(1, 4, 2, 0, rng)), [])

    def test_the_entropy_bonus_works_against_certainty(self):
        steps, n, t = 16, 8, torch.from_numpy
        sure, after = torch.tensor([0.97, 0.01, 0.01, 0.01]), {}
        for entropy in (0.0, 0.5):
            rng, net = np.random.default_rng(0), small_net()
            roll = dict(obs=t(rng.normal(size=(steps, n, 6)).astype(np.float32)), first=torch.zeros(steps, n, dtype=torch.bool),
                        actions=torch.zeros(steps, n, dtype=torch.long), rewards=torch.zeros(steps, n), ends=torch.zeros(steps, n, dtype=torch.bool),
                        policy=sure.expand(steps, n, 4), log_p=torch.zeros(steps, n), returns=torch.zeros(steps, n), advantages=torch.zeros(steps, n),
                        state=(torch.zeros(n, 8), torch.zeros(n, 8)))
            c = dict(unroll=4, unroll_share=1.0, rng=rng, gradient=0, imitate=1.0, entropy=entropy, shared=0, max_grad_norm=1.0)
            optimizer = torch.optim.Adam(net.parameters(), 1e-2)
            for _ in range(80):
                out = losses(net, draw([roll], [(0, i) for i in range(n)]), c)
                step(net, optimizer, out, c)
            after[entropy] = float(out['entropy'])
        self.assertLess(after[0.0], 0.4)
        self.assertGreater(after[0.5], after[0.0] + 0.2)

    def test_what_is_written_down_about_every_input(self):
        """The chance of the played input, for PPO's ratio, belongs to what it was drawn from: the search or the network alone."""
        for act in ('network', 'search'):
            with tempfile.TemporaryDirectory() as folder:
                c = {**TASK, **json.loads((ROOT / 'configs' / 'ppo-memory.json').read_text()), **DEFAULTS}
                c.update(lstm=16, num_steps=16, columns=4, updates=1, simulations=4, seed=0, width=32, gradient=1.0, act=act, replay=1, trust=2.0)
                envs = make_envs(c)
                c['steps'] = 16 * envs.num_envs
                envs.close()
                kept = []
                def spy(replay, picks):
                    kept.append(replay[0])
                    return draw(replay, picks)
                with mock.patch('wand_agent.muzero.draw', spy):
                    torch.manual_seed(0)
                    agent = ActorCritic(3, 2, (8,), 'relu', True, 16, 1)
                    net = MuZeroNet(agent, 32)
                    nn.init.normal_(net.agent.critic.weight, std=3.0)   # so that the search has an opinion
                    start = {k: v.clone() for k, v in net.state_dict().items()}
                    train(c, Path(folder), net)
                roll, net = kept[0], MuZeroNet(ActorCritic(3, 2, (8,), 'relu', True, 16, 1), 32)
                net.load_state_dict(start)
                with torch.no_grad():
                    _, h, _ = net.observe(roll['obs'], tuple(x[None] for x in roll['state']), roll['first'])
                    own = net.predict(h)[0].log_softmax(-1)
                self.assertGreater(float((roll['policy'] - own.exp()).abs().max()), 0.02)
                source = own if act == 'network' else roll['policy'].log()
                torch.testing.assert_close(roll['log_p'], source.gather(-1, roll['actions'][..., None])[..., 0], atol=1e-4, rtol=0)
                row = json.loads(Path(folder, 'metrics.jsonl').read_text())
                self.assertAlmostEqual(row['search_kl'], float((roll['policy'] * (roll['policy'].log() - own)).sum(-1).mean()), places=4)

    def test_run_from_a_given_agent_teaches_the_model_first(self):
        with tempfile.TemporaryDirectory() as folder:
            c = {**TASK, **json.loads((ROOT / 'configs' / 'ppo-memory.json').read_text()), **DEFAULTS}
            c.update(lstm=16, num_steps=16, columns=4, updates=2, simulations=4, seed=0, width=32, model_updates=5, gradient=1.0)
            envs = make_envs(c)
            batch, agent = 16 * envs.num_envs, ActorCritic(envs.obs_dim, envs.n_actions, c['hidden'], c['activation'], True, 16, 1)
            envs.close()
            given = agent.actor.weight.detach().clone()
            c.update(model_steps=2 * batch, steps=4 * batch)
            net = train(c, Path(folder), agent)
            rows = [json.loads(line) for line in Path(folder, 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([r['model_only'] for r in rows], [True, True, False, False])
            self.assertEqual(['reward' in r for r in rows], [False, True, True, True])
            self.assertEqual(['policy' in r for r in rows], [False, False, True, True])
            self.assertEqual(['gradient' in r for r in rows], [False, False, True, True])
            self.assertEqual([r['learning_rate'] for r in rows[:2]], [0, 0])
            self.assertAlmostEqual(rows[2]['learning_rate'], c['learning_rate'] * 1 / c['warmup'])   # falls from the first iteration of learning
            self.assertAlmostEqual(rows[3]['learning_rate'], c['learning_rate'] * 0.5 * 2 / c['warmup'])   # on, and rises during the warm-up
            self.assertFalse(torch.equal(net.agent.actor.weight, given))
            first = load(Path(folder, f'step-{2 * batch:09d}.npz'))   # saved after the model has learned
            self.assertTrue(torch.equal(first.agent.actor.weight, given))
        with tempfile.TemporaryDirectory() as folder:   # nothing but the model phase; its games are kept
            c.update(model_steps=2 * batch + 1, steps=2 * batch + 1, keep_lessons=1)
            train(c, Path(folder), agent)
            rows = [json.loads(line) for line in Path(folder, 'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(['reward' in r for r in rows], [False, True])
            self.assertEqual(Lessons.load(Path(folder, 'lessons.npz')).arrays[3].shape, (16, 2 * batch // 16))
        with tempfile.TemporaryDirectory() as folder:   # from a MuZero network: no model phase
            c.update(model_steps=2 * batch, steps=batch)
            train(c, Path(folder), first)
            self.assertFalse(json.loads(Path(folder, 'metrics.jsonl').read_text().splitlines()[0])['model_only'])

    def test_short_run_on_the_memory_task(self):
        with tempfile.TemporaryDirectory() as folder:
            c = {**TASK, **json.loads((ROOT / 'configs' / 'ppo-memory.json').read_text()), **DEFAULTS}
            c.update(lstm=16, steps=2000, num_steps=16, columns=4, updates=2, simulations=4, seed=0, width=32)
            train(c, Path(folder))
            summary = json.loads(Path(folder, 'summary.json').read_text())
            self.assertEqual(summary['status'], 'finished')
            self.assertTrue(Path(folder, 'latest.npz').exists())


if __name__ == '__main__':
    unittest.main()
# // END GENAI
