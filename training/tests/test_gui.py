"""Source/API integration tests; all actual game experiments here use TOY only."""
from __future__ import annotations
from dataclasses import fields
from http.client import HTTPConnection
import json
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import zipfile

from redalpha.core import GameConfig
from redalpha.evolution_plan import EvolutionPlan
from redalpha.trainer import TrainConfig
from redalpha.gui_common import PROJECT, Paths, defaults, normalize_settings, model_catalog, model_file, read_json
from redalpha.gui_server import AppServer, Service


class GuiCoreTests(unittest.TestCase):
    def test_all_dataclass_parameters_covered(self):
        s=defaults()
        self.assertEqual(set(s["game"])|{"mix_dir","node"},{x.name for x in fields(GameConfig)})
        self.assertEqual(set(s["formal_game"])|{"mix_dir","node"},{x.name for x in fields(GameConfig)})
        self.assertEqual(set(s["training"]),{x.name for x in fields(TrainConfig)})
        self.assertEqual((set(s["evolution"])-{"seed_model"})|{"seed_checkpoint"},{x.name for x in fields(EvolutionPlan)})
        self.assertEqual(s["evolution"]["target_new_steps"],1000000)
        self.assertEqual(normalize_settings(s),s)

    def test_bound_fields_and_model_catalog(self):
        with tempfile.TemporaryDirectory() as d:
            paths=Paths(PROJECT,Path(d)); models=model_catalog(paths)
            self.assertGreaterEqual(len(models),2)
            self.assertTrue(model_file(paths,"p:examples/chrono_seed/seed_best.zip","chrono").is_file())
            for ref in ("p:../secret.zip","d:/etc/passwd","p:bridge/node_modules/a.zip","d:job/../../model.zip"):
                with self.assertRaises(ValueError): model_file(paths,ref)
            with self.assertRaises(ValueError):model_file(paths,"p:examples/chrono_seed/seed_best.zip","toy")
            s=defaults(); s["training"]["arbitrary_argument"]="x"
            with self.assertRaises(ValueError):normalize_settings(s)
            s=defaults();s["formal_game"]["backend"]="toy"
            with self.assertRaises(ValueError):normalize_settings(s)

    def test_real_missing_assets_block_before_run(self):
        with tempfile.TemporaryDirectory() as d:
            p=Paths(PROJECT,Path(d));s=Service(p)
            for kind in ("formal_start","formal_preflight","maps"):
                with self.assertRaisesRegex(ValueError,"资源门禁"):s.start({"kind":kind,"settings":defaults(),"name":"guard_test"})
            self.assertFalse(p.runs.exists());self.assertEqual(s.jobs(),[])

    def test_live_process_lock_is_not_recoverable(self):
        from redalpha.gui_tasks import process_exists
        self.assertTrue(process_exists(os.getpid()))
        with self.assertRaises(ValueError):process_exists(0)

    def test_http_session_and_readonly_assets(self):
        with tempfile.TemporaryDirectory() as d:
            srv=AppServer(Service(Paths(PROJECT,Path(d))),0)
            t=threading.Thread(target=srv.serve_forever,daemon=True);t.start()
            def request(path, method="GET", body=None, headers=None):
                c=HTTPConnection("127.0.0.1",srv.server_port,timeout=5)
                c.request(method,path,body,headers or {});r=c.getresponse();data=r.read();c.close();return r.status,data
            try:
                status,html=request("/");self.assertEqual(status,200);self.assertIn(b"app-token",html)
                self.assertEqual(request("/app.js")[0],200)
                self.assertEqual(request("/api/bootstrap")[0],403)
                h={"X-RedAlpha-Token":srv.token}
                c,b=request("/api/bootstrap",headers=h);self.assertEqual(c,200);self.assertEqual(json.loads(b)["state"]["runs"],[])
                self.assertEqual(request("/api/bootstrap",headers={**h,"Origin":"https://example.invalid"})[0],403)
                self.assertEqual(request("/api/bootstrap",headers={**h,"Host":"not-local.invalid"})[0],403)
                self.assertEqual(request("/api/download?ref=p%3Aconfig.example.toml",headers=h)[0],400)
                self.assertEqual(request("/api/jobs/start","POST",json.dumps({"kind":"unknown","settings":defaults()}),{**h,"Content-Type":"application/json"})[0],400)
            finally:srv.shutdown();srv.server_close();t.join(timeout=5)

    @unittest.skipUnless(shutil.which("node"),"需要 Node 运行前端模板测试")
    def test_frontend_templates_and_real_requests(self):
        with tempfile.TemporaryDirectory() as d:
            service=Service(Paths(PROJECT,Path(d)));srv=AppServer(service,0)
            t=threading.Thread(target=srv.serve_forever,daemon=True);t.start()
            try:
                r=subprocess.run([shutil.which("node"),str(PROJECT/"tests/test_gui_frontend.mjs"),srv.origin],
                                 cwd=PROJECT,capture_output=True,text=True,encoding="utf-8",timeout=120)
                self.assertEqual(r.returncode,0,r.stdout+"\n"+r.stderr)
                self.assertIn("actual frontend actions",r.stdout)
                for p in list(service.children.values()):p.wait(timeout=10)
            finally:srv.shutdown();srv.server_close();t.join(timeout=5)


class GuiTaskIntegration(unittest.TestCase):
    def test_real_local_worker_pipeline(self):
        """Exercise detached workers and persisted outputs with complete toy PPO updates."""
        with tempfile.TemporaryDirectory() as d:
            paths=Paths(PROJECT,Path(d));service=Service(paths);settings=defaults()
            def start(kind,**extra):return service.start({"kind":kind,"settings":settings,**extra})
            def wait(job,acceptable=("completed",)):
                deadline=time.monotonic()+60
                while time.monotonic()<deadline:
                    row=next(x for x in service.jobs() if x["id"]==job["id"])
                    if row["status"] not in ("queued","running","pausing"):
                        self.assertIn(row["status"],acceptable,service.job_detail(job["id"])["log"][-4000:])
                        while service.snapshot()["busy"] and time.monotonic()<deadline:time.sleep(.03)
                        return read_json(paths.job(job["id"])/"result.json")
                    time.sleep(.04)
                service.cancel(job["id"]);self.fail("后台任务超时："+job["kind"])
            plan=wait(start("formal_plan"));self.assertEqual(plan["new_decisions"],1000000);self.assertFalse(plan["verified_maps"])
            diag=wait(start("diagnostics"));self.assertTrue(diag["training_ready"])
            check=wait(start("doctor",formal=False));self.assertTrue(check["passed"])
            demo=wait(start("demo"));self.assertEqual(demo["backend"],"toy");self.assertEqual(demo["overall"]["games"],2)
            settings["game"].update(backend="toy",max_minutes=.5,decision_seconds=3.0,opening="learn")
            settings["training"].update(steps=128,workers=1,n_steps=32,batch_size=32,epochs=1,hidden=32,bc_episodes=0,checkpoint_every=32,eval_every=0)
            j=start("train",name="gui_smoke")
            with self.assertRaisesRegex(ValueError,"后台任务"):start("demo")
            trained=wait(j);self.assertEqual(trained["num_timesteps"],128)
            ref=j["run_ref"];detail=service.run_detail(ref);self.assertEqual(detail["summary"]["committed"],128)
            self.assertGreater(len(detail["episodes"]),0);self.assertEqual(detail["summary"]["backend"],"toy")
            model=paths.ref(paths.run(ref)/"latest.zip")
            checked=wait(start("verify_model",model=model));self.assertTrue(checked["verified"])
            bundle=wait(start("bundle_model",model=model));b=paths.resolve(bundle["files"][0]);self.assertTrue(b.is_file())
            with zipfile.ZipFile(b) as z:self.assertEqual(set(z.namelist()),{"latest.zip","latest.meta.json"})
            if any(p["name"]=="onnx" and p["ok"] for p in diag["packages"]):
                exported=wait(start("export_onnx",model=model));self.assertTrue(paths.resolve(exported["files"][0]).is_file());self.assertTrue(paths.resolve(exported["files"][1]).is_file())
            imported=wait(start("import_model",model_path=str(paths.resolve(model)),trusted=True));self.assertTrue(model_file(paths,imported["model"],"toy").is_file())
            plot=wait(start("plot",run_ref=ref));self.assertEqual(paths.resolve(plot["files"][0]).read_bytes()[:8],b"\x89PNG\r\n\x1a\n")
            settings["evaluation"].update(actor=model,opponents=["rule:balanced","rule:defense"],matches=1,replay=False)
            bench=wait(start("benchmark"));self.assertEqual(bench["overall"]["games"],2)
            settings["evaluation"].update(opponents=["rule:balanced"],replay=True)
            match=wait(start("match"));self.assertEqual(match["overall"]["games"],1)
            self.assertTrue(any(a["kind"]=="replay" for a in service.artifacts()))
            settings["evaluation"].update(players=["rule:balanced","rule:rush","rule:defense"],matches=1)
            league=wait(start("tournament"));self.assertEqual(len(league["pairs"]),3)
            self.assertEqual(sum(x["games"] for x in league["leaderboard"]),6)
            # The GUI remains connected to a run from its records even in a fresh Service instance.
            self.assertEqual(Service(paths).run_detail(ref)["summary"]["committed"],128)
            # Request pause during an actual PPO run, then resume precisely from latest.
            settings["training"]["steps"]=3072
            pjob=start("train",name="gui_pause_resume");p=paths.run(pjob["run_ref"])
            deadline=time.monotonic()+30
            while not (p/"latest.meta.json").is_file() and time.monotonic()<deadline:time.sleep(.025)
            self.assertTrue((p/"latest.meta.json").is_file())
            service.cancel(pjob["id"]);paused=wait(pjob,("paused",));n=paused["num_timesteps"]
            self.assertGreater(n,0);self.assertLess(n,3072);self.assertEqual(n%32,0)
            resumed=wait(start("legacy_resume",run_ref=pjob["run_ref"],resume_confirmed=True));self.assertEqual(resumed["num_timesteps"],3072)
            self.assertEqual(service.run_detail(pjob["run_ref"])["summary"]["committed"],3072)
            for child in list(service.children.values()):child.wait(timeout=10)


if __name__=="__main__":unittest.main()
