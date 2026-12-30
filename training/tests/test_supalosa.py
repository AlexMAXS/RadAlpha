import unittest
from unittest.mock import Mock, patch

import numpy as np

from redalpha.cli import parser, train_spec_from_args, csv_values
from redalpha.core import Action, GameConfig
from redalpha.env import RedAlphaEnv
from redalpha.gui_common import actor_spec
from redalpha.policy import OpponentPool
from redalpha.toy import ToyBackend
from redalpha.trainer import TrainConfig, validate_opponents


class SupalosaTests(unittest.TestCase):
    def test_opponent_specs(self):
        args = parser().parse_args(["train", "--backend", "chrono", "--opponent", "supalosa",
                                    "--eval-opponents", "rule:rush,supalosa"])
        spec = train_spec_from_args(args)
        self.assertEqual(spec.eval_opponents, ("rule:rush", "supalosa"))
        with patch("redalpha.trainer.read_meta", side_effect=AssertionError):
            self.assertEqual(validate_opponents(spec, "chrono"), "supalosa")
        args = parser().parse_args(["benchmark", "--backend", "chrono",
                                    "--opponents", "rule:rush,supalosa"])
        self.assertEqual(csv_values(args.opponents), spec.eval_opponents)
        self.assertEqual(actor_spec(Mock(), "supalosa", "chrono"), "supalosa")
        rng = np.random.default_rng(3)
        self.assertEqual(OpponentPool("chrono", "supalosa").choose(rng).name, "supalosa")
        for mode in ("mixed", "curriculum", "rule:rush", "supalosa.zip"):
            self.assertEqual(OpponentPool("chrono", mode).rival_engine, "alpha")

    def test_toy_rejected(self):
        with self.assertRaisesRegex(ValueError, "仅支持 chrono"):
            RedAlphaEnv(GameConfig(), "supalosa")
        for spec in (TrainConfig(opponent="supalosa"), TrainConfig(eval_opponents=("supalosa",))):
            with self.assertRaisesRegex(ValueError, "仅支持 chrono"):
                validate_opponents(spec, "toy")

    def test_guidance_stops_when_only_learner_ready(self):
        config = GameConfig(backend="chrono", mix_dir=".", opening="guided")
        backend = Mock(wraps=ToyBackend())
        with patch("redalpha.env.make_backend", return_value=backend):
            env = RedAlphaEnv(config, "supalosa")
            self.addCleanup(env.close)
            with patch("redalpha.env.opening_ready", side_effect=lambda s: bool(s["base"])):
                _, info = env.reset(seed=4)
            self.assertEqual(backend.reset.call_args.args[0]["rival_engine"], "supalosa")
            self.assertEqual(info["opening_completed"], [True, False])
            self.assertEqual(info["opponent"], "supalosa")
            env.step(Action.WAIT)
            self.assertTrue(all(c.args[1] == Action.WAIT for c in backend.step.call_args_list))
