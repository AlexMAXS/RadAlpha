"""真实引擎集成测试：需要用户自己的合法 MIX 文件/开发测试数据；不随工程打包。"""
import os
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

from redalpha.backend import ChronoBackend
from redalpha.core import Action, GameConfig, N_FEATURES
from redalpha.env import RedAlphaEnv
from redalpha.rules import RulePolicy


@unittest.skipUnless(os.environ.get("REDALPHA_TEST_MIX_DIR"), "缺少本地红警2资源，跳过真实引擎集成测试")
class ChronoIntegrationTests(unittest.TestCase):
    def test_supalosa_guided_opening(self):
        cfg = GameConfig(
            backend="chrono", mix_dir=os.environ["REDALPHA_TEST_MIX_DIR"],
            maps=(os.getenv("REDALPHA_TEST_MAP", "mp06t2.map"),),
            faction="allied", opponent_faction="soviet", max_minutes=6, decision_seconds=4,
            opening="guided", opening_seconds=80,
        )
        env = RedAlphaEnv(cfg, "supalosa")
        self.addCleanup(env.close)
        _, info = env.reset(seed=12, options={"spec": {"swap_slots": True}})
        self.assertEqual(info["opponent"], "supalosa")
        self.assertGreater(env.state["base"], 0)
        self.assertGreater(env.frame.players[1]["base"], 0)
        for _ in range(15):
            env.step(Action.WAIT)
            self.assertTrue(env.frame.executed[1])
            rival = env.frame.players[1]
            self.assertEqual(rival["faction"], 1)
            if rival["power_plants"] or env.frame.done:
                break
        self.assertGreater(rival["power_plants"], 0)

    def test_real_game_reset_build_replay_and_second_game(self):
        cfg = GameConfig(
            backend="chrono", mix_dir=os.environ["REDALPHA_TEST_MIX_DIR"],
            maps=(os.getenv("REDALPHA_TEST_MAP", "mp06t2.map"),),
            faction="allied", opponent_faction="soviet", max_minutes=12, decision_seconds=4,
        )
        env = RedAlphaEnv(cfg, "rule:idle")
        actor = RulePolicy("rush")
        try:
            obs, _ = env.reset(seed=9)
            self.assertEqual(len(obs), N_FEATURES)
            self.assertTrue(env.action_masks()[Action.DEPLOY])
            self.assertEqual(env.state["visible_enemy"], 0)
            seen_base = seen_miner = seen_army = False
            tick = env.frame.tick
            while True:
                a = actor.act(env.state, env.np_random)
                _, _, term, trunc, info = env.step(a)
                seen_base |= env.state["base"] > 0
                seen_miner |= env.state["miners"] > 0
                seen_army |= env.state["army"] > 0
                self.assertGreater(env.frame.tick, tick)
                tick = env.frame.tick
                if term or trunc: break
            self.assertTrue(seen_base and seen_miner and seen_army)
            self.assertIn(info["outcome"], ("win", "loss", "draw"))
            self.assertIsInstance(env.backend, ChronoBackend)
            with TemporaryDirectory() as d:
                replay = Path(env.backend.save_replay(Path(d)))
                self.assertTrue(replay.is_file())
                self.assertGreater(replay.stat().st_size, 0)
            _, info = env.reset(seed=10)
            self.assertEqual(info["outcome"], "ongoing")
            self.assertTrue(env.action_masks()[Action.DEPLOY])
        finally:
            env.close()
