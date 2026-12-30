"""V2 wire, partial observation, terminal semantics and deployment checks."""

import json
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import MaskablePPO
from redalpha.core import GameConfig, RewardLedger, Exchange, State
from redalpha.devices import resolve
from redalpha.env import RedAlphaEnv
from redalpha.policy import ModelActor
from redalpha.thinking import Intel, predict
from redalpha.rules import SwitchingPolicy
from redalpha.trainer import TrainConfig


class V2Tests(TestCase):
    def env(self, **kwargs):
        env = RedAlphaEnv(GameConfig(**kwargs), "rule:idle")
        self.addCleanup(env.close)
        env.search = True
        env.reset(seed=4)
        return env

    def test_wire_fixture(self):
        fixture = json.loads(Path(__file__).with_name("frame_v2.json").read_text())
        s = State.parse(fixture["player"])
        np.testing.assert_allclose(s.encode(), fixture["encoded"], rtol=1e-6)
        for grid in ([0] * 191, [0] * 193, [float("nan")] * 192, [True] * 192):
            with self.assertRaises(ValueError):
                State.parse(dict(fixture["player"], grid=grid))
        for bad in (0, 1, None, False):
            with self.assertRaises(ValueError):
                State.parse(dict(fixture["player"], mask=[bad] + [True] * 29))

    def test_history_and_fog(self):
        env = self.env(faction="allied", opponent_faction="soviet", starting_units=6)
        x = env.policy_obs()
        np.testing.assert_array_equal(x, np.tile(env.state.encode(), 4))
        self.assertNotEqual(x[31], env.policy_obs(1)[31])
        s = env.state
        b = env.backend
        b.spawn(b.sides[1], 11)
        b.ore[(8, 8) if b.sides[1].home == (4, 4) else (23, 23)] = 0
        b.sides[0].observe(b.sides[1])
        self.assertEqual(s, State.parse(b.state(b.sides[0])))
        self.assertFalse(any(s.mask[18:28]))
        y, *_ = env.step(1)
        np.testing.assert_array_equal(y[:-226], x[226:])
        x[:] = 0
        self.assertTrue(env.policy_obs().any())
        self.assertEqual(env.state["base"], 1)

    def test_budget_and_timeout(self):
        ledger = RewardLedger()
        self.assertAlmostEqual(ledger.step(Exchange(1000, 0, 500), 3), 0.01185)
        self.assertAlmostEqual(ledger.step(Exchange(1e8, 1e8), 3), 0.168 - 0.15 - 0.00015)
        self.assertAlmostEqual(ledger.step(Exchange(1e8, 1e8), 3), -0.00015)
        self.assertAlmostEqual(ledger.step(Exchange(), 3, "draw", "game_finished", 0), -0.25)
        ledger = RewardLedger()
        self.assertAlmostEqual(
            sum(ledger.step(Exchange(), 3) for _ in range(399))
            + ledger.step(Exchange(), 3, "draw", "time_limit"),
            -0.51,
        )
        vec = DummyVecEnv([lambda: self.env(max_minutes=0.1)])
        vec.reset()
        vec.step([0])
        _, r, done, infos = vec.step([0])
        self.assertTrue(done[0])
        self.assertFalse(infos[0]["TimeLimit.truncated"])
        self.assertEqual(infos[0]["terminal_observation"].shape, (904,))
        self.assertAlmostEqual(r[0], -0.45015, places=6)
        vec.close()

    def test_events_expiry_and_trigger(self):
        env = self.env()
        intel = Intel()

        def sample(t, units):
            s = replace(env.state, values=dict(env.state.values, time_s=t), events=((t, (0, 0), units),))
            intel.update(s)
            return intel.mode

        air = [[1, 0, 1, 1, "air"]]
        self.assertEqual(sample(0, air), "aa")
        self.assertEqual(sample(1, air), "aa")
        self.assertFalse(intel.changed)
        self.assertEqual(sample(31, []), "economy")
        for t in range(32, 35):
            mode = sample(t, [[i, 0, 50 - t, 0, "vehicle"] for i in range(6)])
        self.assertEqual(mode, "defend")
        self.assertEqual(sample(49, []), "economy")

    def test_search_and_fallback(self):
        torch.set_num_threads(1)
        env = self.env(starting_units=4)
        model = MaskablePPO("MlpPolicy", env, device="cpu", n_steps=16, batch_size=16)
        actor = ModelActor(model)
        actor.search = actor.strategy = True
        obs = env.policy_obs()
        a = actor.act(env.state, env.np_random, obs)
        self.assertTrue(env.state.mask[a])
        self.assertEqual(actor.trace[-1]["reason"], "scored")
        self.assertTrue(all(env.state.mask[k] for k in actor.trace[-1]["candidates"]))
        np.testing.assert_array_equal(obs, env.policy_obs())
        with patch.object(
            model.policy,
            "predict_values",
            return_value=torch.full((2 * len(actor.trace[-1]["candidates"]), 1), float("nan")),
        ):
            a = actor.act(env.state, env.np_random, obs)
        self.assertEqual(a, actor.trace[-1]["base"])
        actor.game_speed = 100
        actor.act(env.state, env.np_random, obs)
        self.assertEqual(actor.trace[-1]["reason"], "budget")
        env.step(1)
        predicted = predict(env.state, 2, False)
        self.assertEqual(predicted[26], 1)
        self.assertLess(predicted[0], env.state.encode()[0])

    def test_defaults_and_devices(self):
        cfg = TrainConfig()
        self.assertEqual((cfg.hidden, cfg.eval_matches, cfg.bc_episodes), (512, 24, 80))
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve("auto"), "cpu")
            with self.assertRaises(RuntimeError):
                resolve("cuda")
        rng = np.random.default_rng(42)
        modes = [SwitchingPolicy(rng) for _ in range(60)]
        self.assertTrue(all(90 <= m.at <= 240 for m in modes))
        self.assertEqual({m.after for m in modes}, {"tech", "rush", "raid"})
