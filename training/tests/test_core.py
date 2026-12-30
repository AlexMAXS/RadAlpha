import math
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from stable_baselines3.common.env_checker import check_env

from redalpha.core import (
    Action, Frame, GameConfig, State, SCHEMA_ID, N_FEATURES, N_ACTIONS, RewardLedger, Exchange,
)
from redalpha.env import RedAlphaEnv
from redalpha.rules import RulePolicy, RULE_NAMES
from redalpha.evaluate import stats, wilson, tournament


class CoreTests(unittest.TestCase):
    def test_gym_contract(self):
        env = RedAlphaEnv(GameConfig(max_minutes=0.5))
        try:
            check_env(env)
        finally:
            env.close()

    def test_fog_and_mask(self):
        env = RedAlphaEnv(GameConfig(credits=16000), "rule:idle")
        try:
            obs, _ = env.reset(seed=2)
            self.assertEqual(obs.shape, (N_FEATURES,))
            self.assertEqual(env.action_masks().shape, (N_ACTIONS,))
            self.assertEqual(env.state["cash"], 16000)
            self.assertEqual(env.state["enemy_value"], 0)
            self.assertEqual(env.state["visible_enemy"], 0)
            self.assertTrue(env.action_masks()[Action.WAIT])
            self.assertTrue(env.action_masks()[Action.DEPLOY])
            self.assertFalse(env.action_masks()[Action.TANK])
            self.assertTrue(np.isfinite(obs).all())
        finally:
            env.close()

    def test_invalid_action_is_safe_wait(self):
        env = RedAlphaEnv(GameConfig(), "rule:idle")
        try:
            env.reset(seed=3)
            _, reward, term, trunc, info = env.step(Action.TANK)
            self.assertEqual(info["action"], Action.WAIT)
            self.assertEqual(info["invalid_actions"], 1)
            self.assertFalse(info["action_executed"])
            self.assertTrue(math.isfinite(reward))
            self.assertFalse(term or trunc)
            self.assertEqual(env.state["army"], 0)
        finally:
            env.close()

    def test_timeout_not_fake_win(self):
        env = RedAlphaEnv(GameConfig(max_minutes=0.1, decision_seconds=3), "rule:idle")
        try:
            env.reset(seed=4)
            for _ in range(2):
                _, reward, term, trunc, info = env.step(Action.WAIT)
            self.assertTrue(term)
            self.assertFalse(trunc)
            self.assertEqual(info["outcome"], "draw")
            self.assertEqual(info["reason"], "time_limit")
            self.assertAlmostEqual(reward,-.45015)
        finally:
            env.close()

    def test_toy_seed_reproducibility(self):
        cfg = GameConfig(max_minutes=2)
        a, b = RedAlphaEnv(cfg, "rule:rush"), RedAlphaEnv(cfg, "rule:rush")
        try:
            x, _ = a.reset(seed=7)
            y, _ = b.reset(seed=7)
            np.testing.assert_array_equal(x, y)
            for _ in range(20):
                action = int(np.flatnonzero(a.action_masks())[-1])
                x, ra, ta, xa, ia = a.step(action)
                y, rb, tb, xb, ib = b.step(action)
                np.testing.assert_array_equal(x, y)
                self.assertEqual((ra, ta, xa), (rb, tb, xb))
                self.assertEqual(ia, ib)
                if ta or xa:
                    break
        finally:
            a.close()
            b.close()

    def test_rule_watch_legal_list(self):
        for style in RULE_NAMES:
            env = RedAlphaEnv(GameConfig(max_minutes=1.5), opponent="rule:balanced")
            try:
                env.reset(seed=8)
                p = RulePolicy(style)
                for _ in range(30):
                    action = p.act(env.state, env.np_random)
                    self.assertTrue(env.action_masks()[action], style)
                    _, r, t, x, _ = env.step(action)
                    self.assertTrue(math.isfinite(r))
                    if t or x:
                        break
            finally:
                env.close()

    def test_schema_and_bounds(self):
        env = RedAlphaEnv(GameConfig(), "rule:idle")
        try:
            env.reset(seed=4)
            state = env.state
            wrong = dict(state.values)
            wrong["mask"] = [False] * N_ACTIONS
            with self.assertRaises(ValueError):
                State.parse(wrong)
            self.assertEqual(state.encode().shape,(226,))
            self.assertAlmostEqual(RewardLedger().step(Exchange(1000,1000),3),.00185)
            with self.assertRaises(ValueError):
                Frame.parse({"schema": "not-this-model"})
        finally:
            env.close()

    def test_statistics_and_round_robin(self):
        a, b = wilson(1, 1)
        self.assertLess(a, 0.5)
        self.assertAlmostEqual(b, 1)
        report = stats([{"outcome": "draw", "episode_steps": 3, "invalid_actions": 0, "game_seconds": 9}])
        self.assertEqual(report["score"], 0.5)
        with TemporaryDirectory() as d:
            result = tournament(GameConfig(max_minutes=0.3), ["rule:idle", "rule:rush"], 2, 9, Path(d) / "elo.json")
            self.assertEqual(len(result["leaderboard"]), 2)
            self.assertEqual(sum(r["games"] for r in result["leaderboard"]), 4)
            self.assertAlmostEqual(sum(r["elo"] for r in result["leaderboard"]), 2000.0, places=1)

    def test_configuration_guardrails(self):
        with self.assertRaises(ValueError):
            GameConfig(backend="chrono", mix_dir="").validate()
        with self.assertRaises(ValueError):
            GameConfig(decision_seconds=0).validate()
        with self.assertRaises(ValueError):
            GameConfig(shaping=10).validate()

    def test_symmetric_guided_opening(self):
        env = RedAlphaEnv(GameConfig(opening="guided", max_minutes=5), "rule:idle")
        try:
            _, info = env.reset(seed=9)
            self.assertEqual(info["opening_completed"], [True, True])
            self.assertGreater(info["opening_steps"], 0)
            self.assertEqual(info["episode_steps"], 0)
            self.assertEqual(env.frame.players[0]["miners"], env.frame.players[1]["miners"])
            self.assertGreaterEqual(env.state["miners"], 2)
        finally:
            env.close()
