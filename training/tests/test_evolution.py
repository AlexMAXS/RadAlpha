"""Source-only tests. All fake map/engine/model fixtures below are synthetic, not RA2 assets."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile
import json

import numpy as np

from redalpha.core import Action, GameConfig, PROJECT_ROOT, N_ACTIONS
from redalpha.env import RedAlphaEnv
from redalpha.evolution_plan import EvolutionPlan, load_plan, plan_signature
from redalpha.evolution_store import (RUN_SCHEMA, commit_checkpoint, exclusive_run,
    freeze_copy, load_state, validated_checkpoint, relative_file)
from redalpha.formal_assets import ResourceBlocked, asset_manifest, preflight_maps, REQUIRED_MIN_SIZE
from redalpha.formal_eval import evaluate_matrix, evaluation_cases, PauseRequested
from redalpha.league_system import (STAGES, choose_stage, curriculum, validate_curriculum,
    promotion_screen, head_to_head_pass)
from redalpha.evolution import Runner, launch
from redalpha.policy import load_model, read_meta, write_json, OpponentPool


class FakeModel:
    def __init__(self, count=8192, n_steps=250, stop: Path | None=None):
        self.num_timesteps=count
        self.n_steps=n_steps
        self.gamma=.995
        self.stop=stop
        self._n_updates=0

    def save(self,path):
        with ZipFile(path,"w") as z:
            z.writestr("synthetic-unit-test", str(self.num_timesteps))

    def learn(self,total_timesteps,**kwargs):
        self.num_timesteps += total_timesteps
        self._n_updates += 1
        if self.stop is not None:
            self.stop.write_text("synthetic pause request",encoding="utf-8")
            self.stop=None
        return self


def initial_state(target=1000):
    return {"schema":RUN_SCHEMA,"signature":"synthetic-signature","status":"running",
            "target_new_steps":target,"seed_base_steps":8192,"committed_new_steps":-1,
            "stage":"S1","checkpoint_history":[],"validation_history":[]}


class PlanTests(TestCase):
    def setUp(self):
        self.game,self.plan=load_plan(PROJECT_ROOT/"config.evolution_1m.toml")

    def test_exact_million_and_seed_count(self):
        self.assertEqual(self.plan.target_new_steps,1_000_000)
        self.assertEqual(self.plan.rollout,1000)
        self.assertEqual(self.plan.summary(self.game)["rollout_count"],1000)
        self.assertEqual(self.plan.summary(self.game)["validation_cases"],120)
        self.assertEqual(self.plan.summary(self.game)["holdout_cases"],400)
        self.assertTrue(self.plan.seed_checkpoint.endswith("chrono_v2/best.zip"))
        for workers in (1,2,4,8):
            replace(self.plan,workers=workers).validate(self.game)

    def test_no_toy_development_maps_or_overlap(self):
        with self.assertRaises(ValueError): self.plan.validate(replace(self.game,backend="toy"))
        with self.assertRaises(ValueError):
            self.plan.validate(replace(self.game,maps=("simple-1v1-no-preview.map","a.map","b.map")))
        with self.assertRaises(ValueError):
            replace(self.plan,validation_maps=(self.game.maps[0],)).validate(self.game)
        with self.assertRaises(ValueError):
            replace(self.plan,target_new_steps=999999).validate(self.game)
        with self.assertRaises(ValueError):
            replace(self.plan,validation_opponents=("rule:idle",)).validate(self.game)

    def test_signature_binds_maps_and_assets(self):
        first=plan_signature(self.game,self.plan,"asset-sha","seed-sha")
        self.assertEqual(first,plan_signature(replace(self.game,mix_dir="/moved/path"),self.plan,"asset-sha","seed-sha"))
        self.assertNotEqual(first,plan_signature(self.game,self.plan,"other-assets","seed-sha"))
        self.assertNotEqual(first,plan_signature(replace(self.game,maps=tuple(reversed(self.game.maps))),self.plan,"asset-sha","seed-sha"))

    def test_balanced_schedule_without_game_resources(self):
        # TOY is used only as a deterministic reset/schedule unit test, not training.
        cfg=GameConfig(backend="toy",maps=("a.map","b.map","c.map"),balanced_cycle=True,max_minutes=.2)
        env=RedAlphaEnv(cfg,"rule:idle")
        cases=set()
        try:
            for i in range(24):
                env.reset(seed=9 if i==0 else None)
                cases.add((env.spec["map_name"],tuple(env.spec["factions"]),env.spec["swap_slots"]))
            self.assertEqual(len(cases),24)
        finally:
            env.close()

    def test_matrix_balancing(self):
        rows=evaluation_cases(("a.map","b.map"),2,340010)
        self.assertEqual(len(rows),16)
        self.assertEqual(len({r["seed"] for r in rows}),16)
        self.assertEqual(len({(r["map_name"],tuple(r["factions"]),r["swap_slots"]) for r in rows}),16)

    def test_stage_and_promotion(self):
        self.assertEqual(choose_stage(99_999,1_000_000,1).code,"S1")
        self.assertEqual(choose_stage(700_000,1_000_000,.41).code,"S2")
        self.assertEqual(choose_stage(700_000,1_000_000,.53).code,"S4")
        for stage in STAGES:
            d=curriculum(stage,"champion_000000000000.zip",0,1_000_000,.6)
            validate_curriculum(d)
        with self.assertRaises(ValueError):
            validate_curriculum({**d,"champion":"../bad.zip"})
        old={"overall":{"score":.5,"invalid_rate":0},"by_map":{"a":{"score":.5},"b":{"score":.5}}}
        good={"overall":{"score":.54,"invalid_rate":0},"by_map":{"a":{"score":.53},"b":{"score":.55}}}
        self.assertTrue(promotion_screen(good,old,margin=.025,map_tolerance=.1,max_invalid=.01)[0])
        bad={"overall":{"score":.6,"invalid_rate":0},"by_map":{"a":{"score":.3},"b":{"score":.9}}}
        self.assertFalse(promotion_screen(bad,old,margin=.025,map_tolerance=.1,max_invalid=.01)[0])
        self.assertFalse(head_to_head_pass({"overall":{"score":.49}},.5))

    def test_incompatible_seed(self):
        with self.assertRaisesRegex(ValueError,"v1"):
            load_model(PROJECT_ROOT/"examples/chrono_seed/seed_best.zip","chrono")

class AssetGateTests(TestCase):
    def test_missing_assets_never_start_engine_or_create_run(self):
        game,plan=load_plan(PROJECT_ROOT/"config.evolution_1m.toml")
        with TemporaryDirectory() as d:
            root=Path(d)/"new_run"
            with patch("redalpha.evolution.preflight_maps") as checker:
                with self.assertRaises(ResourceBlocked): launch(game,plan,root,confirmed=True,resume=False)
                checker.assert_not_called()
            self.assertFalse(root.exists())

    def test_placeholder_and_ownership_gate(self):
        with TemporaryDirectory() as d:
            p=Path(d)
            for n in REQUIRED_MIN_SIZE: (p/n).write_bytes(b"synthetic placeholder")
            with self.assertRaises(ResourceBlocked): asset_manifest(d,confirmed=False)
            with self.assertRaises(ResourceBlocked): asset_manifest(d,confirmed=True)

    def test_fingerprint_is_content_bound_and_preflight_still_required(self):
        # These are sparse synthetic files, not real MIX data. Size checks alone
        # intentionally cannot establish real game compatibility.
        with TemporaryDirectory() as d:
            p=Path(d)
            for n,size in REQUIRED_MIN_SIZE.items():
                with (p/n).open("wb") as f: f.truncate(size)
            a=asset_manifest(d,confirmed=True)
            with (p/"ra2.mix").open("r+b") as f: f.write(b"synthetic")
            b=asset_manifest(d,confirmed=True)
            self.assertNotEqual(a["fingerprint"],b["fingerprint"])
            game,plan=load_plan(PROJECT_ROOT/"config.evolution_1m.toml",mix_override=d)
            root=p/"run"
            with patch("redalpha.evolution.inspect_seed",return_value={"sha256":"fixture"}),patch("redalpha.evolution.preflight_maps",side_effect=ResourceBlocked("synthetic engine rejects files")):
                with self.assertRaises(ResourceBlocked): launch(game,plan,root,confirmed=True,resume=False)
            self.assertFalse(root.exists())

    def test_map_preflight_protocol_synthetic_engine(self):
        class Player(dict):
            def __init__(self, ready):
                super().__init__(base=int(ready), power_plants=int(ready), power=50 if ready else 0,
                                 refineries=int(ready), miners=2 if ready else 0,
                                 barracks=int(ready), factories=int(ready))
                self.mask=[False]*N_ACTIONS
                self.mask[Action.WAIT]=True
                self.mask[Action.DEPLOY]=not ready
        class Engine:
            def __init__(self,cfg,connected=True):
                self.maps=list(cfg.maps)+list(plan.validation_maps)+list(plan.holdout_maps)
                self.hello={"mode":"offline-only","engine":"synthetic-unit-test"}
                self.connected=connected
                self.closed=False
            def reset(self,spec):
                self.name=spec["map_name"]; self.tick=0
                return SimpleNamespace(players=(Player(False),Player(False)),done=False,tick=0,seconds=0)
            def map_info(self):
                return {"map_name":self.name,"players":2,"ground_connected":self.connected,"reason":"synthetic"}
            def step(self,a,b):
                self.tick+=15
                return SimpleNamespace(players=(Player(True),Player(True)),done=False,tick=self.tick,seconds=self.tick/15)
            def close(self): self.closed=True
        with TemporaryDirectory() as d:
            game,plan=load_plan(PROJECT_ROOT/"config.evolution_1m.toml",mix_override=d)
            assets={"available":True,"source":"user-supplied-original-ra2-confirmed","fingerprint":"synthetic-test"}
            fake=Engine(game)
            cert=preflight_maps(game,plan,assets,engine_factory=lambda _:fake)
            self.assertEqual(len(cert["checked"]),8)
            self.assertTrue(fake.closed)
            self.assertTrue(all(len(m["cases"])==2 for m in cert["checked"]))
            broken=Engine(game,False)
            with self.assertRaises(ResourceBlocked):
                preflight_maps(game,plan,assets,engine_factory=lambda _:broken)
            self.assertTrue(broken.closed)


class MatrixTests(TestCase):
    def test_balanced_matrix_and_pause_with_fake_environment(self):
        game,plan=load_plan(PROJECT_ROOT/"config.evolution_1m.toml")
        class Env:
            def __init__(self,cfg,opponent):
                self.map=cfg.maps[0]; self.opponent=opponent
                self.state=None; self.np_random=np.random.default_rng(0)
            def reset(self,seed,options):
                self.case=options["spec"]; return None,{}
            def policy_obs(self):return np.zeros(904)
            def step(self,action):
                return None,0,True,False,{"map":self.map,"outcome":"draw","game_seconds":20,
                                         "episode_steps":1,"invalid_actions":0}
            def close(self): pass
        actor=SimpleNamespace(name="synthetic",act=lambda *_:0)
        report=evaluate_matrix(actor,game,plan.validation_maps,("rule:rush","rule:defense"),2,123,
                               kind="synthetic-matrix-test",env_factory=Env)
        self.assertEqual(report["case_count"],32)
        self.assertEqual(report["overall"]["score"],.5)
        self.assertTrue(all(x["games"]==16 for x in report["by_map"].values()))
        with self.assertRaises(PauseRequested):
            evaluate_matrix(actor,game,plan.validation_maps,("rule:rush",),1,123,
                            kind="synthetic-matrix-test",env_factory=Env,stop_requested=lambda:True)


class StoreTests(TestCase):
    def test_lock_does_not_overwrite_another_run(self):
        with TemporaryDirectory() as d:
            root=Path(d).resolve()
            with exclusive_run(root):
                with self.assertRaises(RuntimeError):
                    with exclusive_run(root): pass
                self.assertTrue((root/".evolution.lock").is_file())
            self.assertFalse((root/".evolution.lock").exists())

    def test_committed_checkpoint_and_frozen_immutability(self):
        with TemporaryDirectory() as d:
            root=Path(d).resolve()
            state=initial_state()
            first=commit_checkpoint(root,state,FakeModel(),0,rollout=250,extra={})
            second=commit_checkpoint(root,state,FakeModel(8442),250,rollout=250,extra={})
            self.assertEqual(validated_checkpoint(root,load_state(root),"synthetic-signature",250,1000),second)
            self.assertTrue(first.is_file())
            with self.assertRaises(ValueError):
                commit_checkpoint(root,state,FakeModel(8443),251,rollout=250,extra={})
            with self.assertRaises(ValueError):
                validated_checkpoint(root,load_state(root),"changed-assets",250,1000)
            frozen=root/"league"/"snapshot_000000000250.zip"
            freeze_copy(second,frozen)
            freeze_copy(second,frozen)
            with self.assertRaises(ValueError): freeze_copy(first,frozen)
            with self.assertRaises(ValueError): relative_file(root,"../../outside.zip")

    def test_pause_resume_exact_budget_with_fake_runner(self):
        game,plan=load_plan(PROJECT_ROOT/"config.evolution_1m.toml")
        plan=replace(plan,workers=1,target_new_steps=1000,checkpoint_every=500,
                     validation_every=500,snapshot_every=500)
        with TemporaryDirectory() as d:
            root=Path(d).resolve()
            state=initial_state()
            cp=commit_checkpoint(root,state,FakeModel(),0,rollout=250,extra={})
            class Vec:
                def seed(self,seed): pass
                def close(self): pass
            def loader(path,backend,env=None,device="cpu",rollout_overrides=None):
                n=read_meta(path,"chrono")["num_timesteps"]
                return FakeModel(n,250,root/"STOP" if env is not None and n==8192 else None)
            with patch("redalpha.evolution.load_model",side_effect=loader), \
                 patch("redalpha.evolution.DummyVecEnv",side_effect=lambda factories:Vec()), \
                 patch.object(Runner,"checkpoint_tasks"), patch.object(Runner,"final_holdout"):
                paused=Runner(game,plan,root,state).run(cp)
                self.assertEqual(paused["status"],"paused")
                self.assertEqual(paused["committed_new_steps"],250)
                (root/"STOP").rename(root/"STOP.synthetic-consumed")
                cp2=validated_checkpoint(root,paused,"synthetic-signature",250,1000)
                done=Runner(game,plan,root,paused).run(cp2)
                self.assertEqual(done["status"],"completed")
                self.assertEqual(done["committed_new_steps"],1000)
                self.assertEqual(read_meta(relative_file(root,done["checkpoint"]))["num_timesteps"],9192)

    def test_frozen_league_sampling_has_no_weak_at_s4(self):
        with TemporaryDirectory() as d:
            root=Path(d).resolve(); state=initial_state()
            cp=commit_checkpoint(root,state,FakeModel(),0,rollout=250,extra={})
            league=root/"league"
            freeze_copy(cp,league/"snapshot_000000000000.zip")
            freeze_copy(cp,league/"champion_000000000000.zip")
            write_json(league/"curriculum.json",curriculum(STAGES[3],"champion_000000000000.zip",1000,1000,.6))
            pool=OpponentPool("chrono","evolution",str(league),True)
            rng=np.random.default_rng(123)
            with patch("redalpha.policy.get_actor",side_effect=lambda spec,backend:SimpleNamespace(name=Path(spec).stem)):
                names=[pool.choose(rng).name for _ in range(80)]
            self.assertFalse(any(n in ("rule:idle","rule:random") for n in names))
            self.assertTrue(any(n.startswith("champion_") for n in names))
            self.assertTrue(any(n.startswith("snapshot_") for n in names))
