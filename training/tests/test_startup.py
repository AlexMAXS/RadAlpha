from __future__ import annotations

from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from redalpha.gui_common import PROJECT, Paths, atomic_json, defaults, read_json
from redalpha.gui_server import AppServer, Service, local_probe, main, start_http, stop_http, PRODUCT


def request(port,path,method="GET",headers=None,body=None):
    c=HTTPConnection("127.0.0.1",port,timeout=10)
    try:c.request(method,path,body,headers or {});r=c.getresponse();return r.status,r.read()
    finally:c.close()


class StartupTests(unittest.TestCase):
    def test_ready_before_blocking_browser_launch_and_reuse(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);opened=threading.Event();release=threading.Event();result=[]
            def browser(_url):opened.set();release.wait(10);return True
            with patch("redalpha.gui_server.webbrowser.open",side_effect=browser):
                t=threading.Thread(target=lambda:result.append(main(["--data",str(base),"--port","0"])),daemon=True);t.start()
                try:
                    self.assertTrue(opened.wait(15),"Browser callback was never invoked after readiness")
                    previous=read_json(base/"server.json");self.assertIsNotNone(previous)
                    self.assertTrue(local_probe(previous["url"],previous["instance"],full=True)["ready"])
                    # The other launcher reuses the verified currently running instance.
                    self.assertEqual(main(["--data",str(base),"--no-browser"]),0)
                    self.assertEqual(read_json(base/"server.json")["instance"],previous["instance"])
                    self.assertFalse(release.is_set())
                finally:
                    previous=read_json(base/"server.json")
                    if previous:
                        port=int(previous["url"].rsplit(":",1)[1]);code,html=request(port,"/")
                        if code==200:
                            token=re.search(rb'<meta name="app-token" content="([^"]+)"',html)[1].decode()
                            request(port,"/api/shutdown","POST",{"X-RedAlpha-Token":token,"Content-Type":"application/json"},'{"confirmed":true}')
                    release.set();t.join(timeout=15)
                self.assertEqual(result,[0]);self.assertTrue((base/"startup.log").is_file())

    def test_localhost_alias_and_health_keep_api_auth(self):
        with tempfile.TemporaryDirectory() as d:
            server=AppServer(Service(Paths(PROJECT,Path(d))),0);t=start_http(server)
            try:
                code,raw=request(server.server_port,"/health");self.assertEqual(code,200);self.assertEqual(json.loads(raw)["product"],PRODUCT)
                host=f"localhost:{server.server_port}";h={"Host":host,"Origin":"http://"+host,"X-RedAlpha-Token":server.token}
                self.assertEqual(request(server.server_port,"/api/bootstrap",headers=h)[0],200)
                self.assertEqual(request(server.server_port,"/api/bootstrap",headers={**h,"Origin":"https://example.invalid"})[0],403)
                self.assertEqual(request(server.server_port,"/api/bootstrap",headers={"Host":host})[0],403)
                self.assertTrue(local_probe(server.origin,server.instance,full=True)["ready"])
                with self.assertRaises(RuntimeError):local_probe(server.origin,"wrong-instance")
            finally:stop_http(server,t)

    def test_slow_resource_probe_keeps_gui_available(self):
        with tempfile.TemporaryDirectory() as d:
            paths=Paths(PROJECT,Path(d));service=Service(paths);s=defaults();s["resource"]={"mix_dir":"synthetic-unavailable-path-for-unit-test","confirmed":True}
            atomic_json(paths.settings,s);entered=threading.Event();release=threading.Event()
            def fake(_r):entered.set();release.wait(3);return {"state":"missing","message":"test unavailable","files":[]}
            with patch("redalpha.gui_server.resource_hint",side_effect=fake):
                try:
                    a=time.monotonic();data=service.snapshot();self.assertLess(time.monotonic()-a,2)
                    self.assertTrue(entered.wait(1));self.assertEqual(data["resource"]["state"],"checking")
                    with self.assertRaisesRegex(ValueError,"资源门禁"):
                        service.start({"kind":"formal_start","settings":s,"name":"never-created"})
                    self.assertFalse(paths.runs.exists())
                finally:release.set()
                service.resource_probe[1].join(timeout=5)
                self.assertEqual(service.resource_status(s["resource"])["state"],"missing")

    def test_diagnose_without_installed_training_packages(self):
        with tempfile.TemporaryDirectory() as d:
            p=subprocess.run([sys.executable,"-S","-m","redalpha.gui_server","--data",d,"--diagnose","--no-browser"],cwd=PROJECT,capture_output=True,text=True,encoding="utf-8",timeout=30)
            self.assertEqual(p.returncode,0,p.stdout+"\n"+p.stderr)
            result=read_json(Path(d)/"startup_check.json")
            self.assertTrue(result["ready"]);self.assertTrue(result["checked_bootstrap"]);self.assertFalse(result["game_started"])
            self.assertFalse((Path(d)/"runs").exists())

    @unittest.skipUnless(shutil.which("node"),"需要 Node 运行前端连接测试")
    def test_frontend_connection_recovery(self):
        p=subprocess.run([shutil.which("node"),str(PROJECT/"tests/test_gui_connection.mjs")],cwd=PROJECT,capture_output=True,text=True,encoding="utf-8",timeout=10)
        self.assertEqual(p.returncode,0,p.stdout+"\n"+p.stderr);self.assertIn("finite timeout",p.stdout)


if __name__=="__main__":unittest.main()
