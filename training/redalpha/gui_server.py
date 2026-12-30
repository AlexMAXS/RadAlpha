"""RED-ALPHA command center: authenticated loopback-only GUI and detached local jobs."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
from datetime import datetime, timezone
import hmac
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from logging.handlers import RotatingFileHandler
import mimetypes
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import threading
from tempfile import TemporaryDirectory
from time import monotonic
from urllib.parse import parse_qs, quote, urlsplit
from uuid import uuid4
import webbrowser

from .gui_common import (PROJECT, VERSION, LIVE_STATES, Paths, atomic_json, defaults, file_lock, lock_held,
                         model_catalog, model_file, normalize_settings, read_json, resource_hint,
                         run_paths, settings_or_default, utc)


TASKS={"diagnostics":"环境与计算设备自检","install_training":"安装训练依赖（CPU）","install_onnx":"安装 ONNX 依赖",
       "build_bridge":"安装并构建游戏桥接器","doctor":"游戏环境核验","maps":"列取真实地图",
       "formal_plan":"百万步计划校验","formal_preflight":"真实多地图预检","formal_start":"正式进化训练",
       "formal_resume":"正式进化续训","train":"自定义 PPO 训练","legacy_resume":"普通 PPO 续训",
       "demo":"教学仿真演示","benchmark":"独立胜率评估","match":"单局对战","tournament":"循环联赛",
       "import_model":"导入可信模型","verify_model":"模型完整性校验","export_onnx":"导出 ONNX 模型",
       "bundle_model":"打包权重与元数据","plot":"生成训练曲线","recover_lock":"核验并恢复正式运行残留锁"}
TRAIN_TASKS={"formal_start","formal_resume","train","legacy_resume"}
REPORT_TASKS={"demo","benchmark","match","tournament","formal_preflight","formal_plan","diagnostics","doctor","maps"}
LOGGER=logging.getLogger("redalpha.gui")
PRODUCT="redalpha-local-gui"


def setup_log(paths: Paths):
    paths.data.mkdir(parents=True,exist_ok=True)
    for h in list(LOGGER.handlers):
        LOGGER.removeHandler(h);h.close()
    LOGGER.setLevel(logging.INFO);LOGGER.propagate=False
    fmt=logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file=RotatingFileHandler(paths.data/"startup.log",maxBytes=512*1024,backupCount=2,encoding="utf-8")
    file.setFormatter(fmt);LOGGER.addHandler(file)
    stream=logging.StreamHandler(sys.stdout);stream.setFormatter(fmt);LOGGER.addHandler(stream)


def age(value):
    try: return max(0,(datetime.now(timezone.utc)-datetime.fromisoformat(value)).total_seconds())
    except (TypeError,ValueError): return 1e10


def tail(path: Path, limit=64*1024):
    if not path.is_file(): return ""
    try:
        with path.open("rb") as f:
            f.seek(max(0,path.stat().st_size-limit)); data=f.read(limit).decode("utf-8","replace")
        return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]","",data)
    except OSError: return ""


def relative_inside(root: Path, relative):
    if not isinstance(relative,str): return None
    p=(root/relative).resolve()
    return p if p.is_relative_to(root.resolve()) and p.is_file() else None


class Service:
    def __init__(self, paths: Paths):
        self.paths=paths; paths.data.mkdir(parents=True,exist_ok=True)
        self.guard=threading.RLock(); self.children={}
        self.resource_guard=threading.Lock();self.resource_probe=None;self.resource_cache=None

    def resource_status(self, resource, *, wait=0.0):
        """Directory probes must never block GUI rendering (e.g. disconnected network drive)."""
        value=dict(resource)
        if not value.get("mix_dir"):return resource_hint(value)
        key=(value.get("mix_dir"),value.get("confirmed") is True)
        with self.resource_guard:
            now=monotonic();cache=self.resource_cache
            if cache and cache[0]==key and now-cache[1]<5:return cache[2]
            if self.resource_probe is None or not self.resource_probe[1].is_alive():
                done=threading.Event()
                def probe():
                    try:result=resource_hint(value)
                    except Exception as e:result={"state":"blocked","message":"资源检查失败："+str(e),"files":[]}
                    with self.resource_guard:self.resource_cache=(key,monotonic(),result)
                    done.set()
                worker=threading.Thread(target=probe,daemon=True,name="resource-check")
                self.resource_probe=(key,worker,done);worker.start()
            else:done=self.resource_probe[2]
        if wait:done.wait(wait)
        with self.resource_guard:
            cache=self.resource_cache
            if cache and cache[0]==key and monotonic()-cache[1]<5:return cache[2]
        return {"state":"checking","message":"正在后台检查资源目录。若目录不可访问，请更换为本机有效路径；检查期间不会启动实际游戏。","files":[]}

    def jobs(self):
        result=[]
        for p in self.paths.jobs.glob("*"):
            if not p.is_dir() or p.is_symlink(): continue
            try: self.paths.job(p.name)
            except ValueError: continue
            status=read_json(p/"status.json")
            if not isinstance(status,dict): continue
            if status.get("status") in LIVE_STATES:
                proc=self.children.get(p.name)
                gone=proc is not None and proc.poll() is not None
                stale=age(status.get("updated"))>25 and not lock_held(self.paths.data/"worker.lock")
                if gone or stale:
                    status=read_json(p/"status.json",status)
                    if status.get("status") in LIVE_STATES:
                        status.update(status="interrupted",phase="进程已结束或失联",message="只保留已落盘的检查点；请选择相应运行续训。",updated=utc())
                        atomic_json(p/"status.json",status)
                elif (p/"CANCEL").exists(): status={**status,"status":"pausing"}
            result.append(status)
            child=self.children.get(p.name)
            if child is not None and child.poll() is not None: self.children.pop(p.name,None)
        return sorted(result,key=lambda a:a.get("created",""),reverse=True)

    def start(self, payload):
        if not isinstance(payload,dict): raise ValueError("任务参数不合法")
        kind=payload.get("kind")
        if kind not in TASKS: raise ValueError("未知的本地任务")
        settings=normalize_settings(payload.get("settings"),self.paths.project)
        with self.guard:
            if any(j["status"] in LIVE_STATES for j in self.jobs()) or lock_held(self.paths.data/"worker.lock"):
                raise ValueError("当前已有后台任务；请等待完成或安全暂停")
            request={"kind":kind,"title":TASKS[kind],"created":utc(),"settings":settings}
            real=kind in ("formal_preflight","formal_start","formal_resume","maps")
            if kind in ("train","benchmark","match","tournament"):
                real=settings["game"]["backend"]=="chrono"
            if kind in ("formal_resume","legacy_resume","plot","recover_lock"):
                p=self.paths.run(payload.get("run_ref")); request["run_ref"]=self.paths.ref(p)
                if not p.is_dir(): raise ValueError("请选择已存在的运行")
                if kind in ("formal_resume","recover_lock") and not (p/"evolution_state.json").is_file(): raise ValueError("请选择正式进化运行")
                if kind=="legacy_resume":
                    prior=read_json(p/"run.json",{}); real=prior.get("game",{}).get("backend")=="chrono"
                    if not prior: raise ValueError("请选择普通 PPO 运行")
                if (kind.endswith("resume") or kind=="recover_lock") and payload.get("resume_confirmed") is not True:
                    raise ValueError("请确认没有其他训练器仍在使用选定运行")
            if kind=="doctor":
                request["formal"]=payload.get("formal") is True
                selected=settings["formal_game" if request["formal"] else "game"]
                real=selected["backend"]=="chrono" and bool(settings["resource"]["mix_dir"])
            if kind=="maps": request["formal"]=True
            if real:
                # Save the draft before a bounded probe, so the GUI can keep polling this
                # exact directory even if the first request needs to wait for a slow disk.
                atomic_json(self.paths.settings,settings)
                hint=self.resource_status(settings["resource"],wait=.8)
                if hint["state"]!="candidate": raise ValueError("真实游戏资源门禁："+hint["message"])
            if kind in ("formal_start","train"):
                path=self.paths.new_run(payload.get("name", ""),"evolution" if kind=="formal_start" else settings["game"]["backend"])
                request["run_ref"]=self.paths.ref(path)
            if kind in ("verify_model","export_onnx","bundle_model") or (kind=="train" and payload.get("model")):
                request["model"]=self.paths.ref(model_file(self.paths,payload.get("model")))
            if kind=="import_model":
                value=payload.get("model_path")
                if not isinstance(value,str) or len(value)>4096 or "\x00" in value or payload.get("trusted") is not True:
                    raise ValueError("请选择 ZIP 并确认其为可信来源")
                request.update(model_path=value,trusted=True)
            if kind in ("install_training","install_onnx","build_bridge") and payload.get("confirmed") is not True:
                raise ValueError("安装依赖会联网并修改本项目环境，需要明确确认")
            key=uuid4().hex[:24]; directory=self.paths.job(key);directory.mkdir(parents=True,exist_ok=False)
            atomic_json(self.paths.settings,settings);atomic_json(directory/"request.json",request)
            status={"id":key,"kind":kind,"title":TASKS[kind],"status":"queued","phase":"启动后台工作进程",
                    "created":request["created"],"updated":utc(),"run_ref":request.get("run_ref"),"message":"等待工作进程"}
            atomic_json(directory/"status.json",status)
            env=os.environ.copy();env.update(PYTHONUTF8="1",PYTHONUNBUFFERED="1",NO_COLOR="1",COLUMNS="110")
            args=[self.paths.interpreter(),"-m","redalpha.gui_tasks","--data",str(self.paths.data),"--job",key]
            options={"creationflags":subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.DETACHED_PROCESS} if os.name=="nt" else {"start_new_session":True}
            try:
                with (directory/"log.txt").open("ab") as log:
                    self.children[key]=subprocess.Popen(args,cwd=self.paths.project,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,**options)
            except OSError as e:
                status.update(status="failed",phase="进程启动失败",message=str(e));atomic_json(directory/"status.json",status);raise ValueError(str(e))
            return status

    def cancel(self,key):
        with self.guard:
            current=next((j for j in self.jobs() if j["id"]==key),None)
            if not current or current["status"] not in LIVE_STATES: raise ValueError("没有可暂停的任务")
            (self.paths.job(key)/"CANCEL").touch(exist_ok=True)
            return {"message":"已请求安全暂停/取消；等待当前引擎调用或完整 PPO 批次结束"}

    def run_summary(self,p: Path, jobs):
        ref=self.paths.ref(p); active=next((j for j in jobs if j.get("run_ref")==ref and j["status"] in LIVE_STATES),None)
        if (p/"evolution_state.json").is_file():
            state=read_json(p/"evolution_state.json",{}); progress=read_json(p/"progress.json",{}); conf=read_json(p/"plan.json",{})
            committed=max(0,state.get("committed_new_steps",0)); goal=state.get("target_new_steps",0)
            counts=state.get("training_episode_counts",{})
            return {"ref":ref,"name":p.name,"kind":"formal","backend":"chrono","status":state.get("status","unknown"),
                    "active":bool(active),"job_id":active["id"] if active else None,"locked":(p/".evolution.lock").is_file(),
                    "committed":committed,"current":max(committed,progress.get("completed_new_steps_in_memory",committed)) if active else committed,
                    "goal":goal,"seed_steps":state.get("seed_base_steps",0),"phase":progress.get("phase","预检"),"stage":state.get("stage","S1"),
                    "score":state.get("champion_validation_score"),"speed":progress.get("new_steps_per_wall_second") if active else None,
                    "eta":progress.get("eta_seconds_including_observed_overhead") if active else None,
                    "eval_done":progress.get("eval_done") if active else None,"eval_total":progress.get("eval_total") if active else None,
                    "counts":{"wins":counts.get("win",0),"losses":counts.get("loss",0),"draws":counts.get("draw",0)},
                    "champion":state.get("champion"),"latest":state.get("checkpoint"),"maps":conf.get("game",{}).get("maps",[]),
                    "snapshots":len(list((p/"league").glob("snapshot_*.zip"))),"updated":state.get("updated_utc"),"last_opponent":progress.get("latest_opponent")}
        config=read_json(p/"run.json",{}); state=read_json(p/"status.json",{}); meta=read_json(p/"latest.meta.json",{})
        committed=meta.get("num_timesteps",0) if (p/"latest.zip").is_file() else 0
        current=state.get("num_timesteps",committed) if active else committed
        raw=state.get("status","preparing")
        # Legacy status can be a stale in-memory sample after interruption; never label it durable.
        return {"ref":ref,"name":p.name,"kind":"standard","backend":config.get("game",{}).get("backend","unknown"),
                "status":raw,"active":bool(active),"job_id":active["id"] if active else None,"locked":False,
                "committed":committed,"current":max(committed,current),"goal":state.get("goal",config.get("training",{}).get("steps",0)),
                "seed_steps":0,"phase":"PPO","stage":None,"score":state.get("best_eval_score"),
                "speed":None,"eta":None,"counts":state.get("recent_50",{}),"champion":"best.zip" if (p/"best.zip").is_file() else None,
                "latest":"latest.zip" if (p/"latest.zip").is_file() else None,"maps":config.get("game",{}).get("maps",[]),
                "snapshots":len(list((p/"league").glob("snapshot_*.zip"))),"updated":config.get("started_utc"),"last_opponent":state.get("latest_opponent")}

    def snapshot(self):
        with self.guard:
            jobs=self.jobs();runs=[self.run_summary(p,jobs) for p in run_paths(self.paths)]
            settings=settings_or_default(self.paths)
            diagnostics=next((read_json(self.paths.job(j["id"])/"result.json") for j in jobs if j["kind"]=="diagnostics" and j["status"]=="completed"),None)
            maps=next((read_json(self.paths.job(j["id"])/"result.json") for j in jobs if j["kind"]=="maps" and j["status"]=="completed"),None)
            latest_preflight=next((j for j in jobs if j["kind"]=="formal_preflight"),None)
            return {"version":VERSION,"server_time":utc(),"jobs":jobs[:60],"active":next((j for j in jobs if j["status"] in LIVE_STATES),None),
                    "busy":lock_held(self.paths.data/"worker.lock"),"runs":runs,"resource":self.resource_status(settings["resource"]),
                    "diagnostics":diagnostics,"map_catalog":maps,"preflight_job":latest_preflight,"models_count":len(model_catalog(self.paths))}

    def run_detail(self,ref):
        p=self.paths.run(ref)
        if p not in run_paths(self.paths): raise ValueError("未找到训练运行")
        with self.guard: summary=self.run_summary(p,self.jobs())
        rows=[];validation=[];config={};curriculum=None
        if summary["kind"]=="formal":
            state=read_json(p/"evolution_state.json",{});config=read_json(p/"plan.json",{})
            for entry in state.get("episode_batches",[])[-30:]:
                path=relative_inside(p,entry)
                if path:
                    batch=read_json(path,{})
                    rows.extend(r for r in batch.get("matches",[]) if r.get("formal_new_step",-1)<=summary["committed"])
            validation=state.get("validation_history",[]);curriculum=read_json(p/"league/curriculum.json")
        else:
            config=read_json(p/"run.json",{})
            for line in tail(p/"episodes.jsonl",1024*1024).splitlines():
                try: row=json.loads(line)
                except ValueError: continue
                if isinstance(row,dict) and row.get("training_step",-1)<=summary["committed"]: rows.append(row)
            for path in sorted((p/"evals").glob("eval_*.json"))[-200:]:
                r=read_json(path,{})
                if "overall" in r: validation.append({"new_steps":r.get("model_steps"),"score":r["overall"].get("score"),"win_rate":r["overall"].get("win_rate")})
        return {"summary":summary,"episodes":rows[-200:],"validation":validation[-200:],"config":config,"curriculum":curriculum}

    def job_detail(self,key):
        p=self.paths.job(key)
        with self.guard: status=next((j for j in self.jobs() if j["id"]==key),None)
        if not status: raise ValueError("任务不存在")
        result=read_json(p/"result.json")
        return {"status":status,"log":tail(p/"log.txt"),"result":self.preview(result),"files":[a for a in self.artifacts() if a["ref"].startswith(self.paths.ref(p)+"/")]}

    def artifacts(self):
        result={}
        def add(p: Path,kind,label=None):
            if not p.is_file() or p.is_symlink(): return
            try: ref=self.paths.ref(p);size=p.stat().st_size
            except (OSError,ValueError): return
            result[ref]={"ref":ref,"name":p.name,"kind":kind,"label":label or p.name,"bytes":size}
        for job in self.jobs():
            p=self.paths.job(job["id"])
            add(p/"log.txt","log",job["title"]+" · 日志")
            add(p/"result.json","report" if job["kind"] in REPORT_TASKS else "result",job["title"]+" · "+job["created"][:19].replace("T"," "))
            for replay in (p/"replays").rglob("*"):
                if replay.suffix.lower() in (".json",".rpl",".replay",".rep"):add(replay,"replay")
        for p in run_paths(self.paths):
            state=read_json(p/"evolution_state.json")
            if state:
                for r in state.get("validation_history",[]):
                    for k in ("report","head_to_head_report"):
                        path=relative_inside(p,r.get(k))
                        if path:add(path,"report",p.name+" · "+k+" · "+str(r["new_steps"]))
                path=relative_inside(p,state.get("final_holdout_report"))
                if path:add(path,"report",p.name+" · 最终留出")
                add(p/"preflight.json","report",p.name+" · 地图预检")
                add(p/"evolution_state.json","result",p.name+" · 已提交状态")
                add(p/"plan.json","result",p.name+" · 实际计划")
            else:
                for path in (p/"evals").glob("eval_*.json"):add(path,"report",p.name+" · "+path.stem)
                add(p/"status.json","result",p.name+" · 状态")
                add(p/"episodes.jsonl","log",p.name+" · 完整对局日志")
                add(p/"imitation.json","report",p.name+" · 模仿学习")
        for p in self.paths.exports.rglob("*"):
            if p.suffix.lower() in (".onnx",".json",".png",".zip"):add(p,"export")
        for m in model_catalog(self.paths):
            p=self.paths.resolve(m["ref"]);add(p,"model");add(p.with_suffix(".meta.json"),"metadata")
        return list(result.values())

    @staticmethod
    def preview(obj):
        if not isinstance(obj,dict):return obj
        out=dict(obj)
        if isinstance(out.get("matches"),list):out["matches_total"]=len(out["matches"]);out["matches"]=out["matches"][-200:]
        if isinstance(out.get("trace"),list):out["trace_total"]=len(out["trace"]);out["trace"]=out["trace"][-500:]
        if isinstance(out.get("pairs"),list):out["pairs"]=[{k:v for k,v in x.items() if k!="matches"} for x in out["pairs"][:300]]
        return out

    def artifact(self,ref):
        item=next((a for a in self.artifacts() if a["ref"]==ref),None)
        if item is None:raise ValueError("文件不在本程序允许的模型或报告列表中")
        return self.paths.resolve(ref),item


class AppServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,service,port):
        self.static=service.paths.project/"redalpha/gui_static"
        for name in ("index.html","boot.js","app.js","app.css","logo.svg"):
            if not (self.static/name).is_file():raise FileNotFoundError("GUI 资源文件缺失："+name+"；请完整解压程序包")
        super().__init__(("127.0.0.1",port),Handler)
        self.service=service;self.token=secrets.token_urlsafe(32);self.origin=f"http://127.0.0.1:{self.server_port}"
        self.instance=uuid4().hex


class Handler(BaseHTTPRequestHandler):
    server: AppServer
    def log_message(self,*args): pass

    def send_headers(self, status, kind, length, extra=None):
        self.send_response(status);self.send_header("Content-Type",kind);self.send_header("Content-Length",str(length))
        self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("X-Frame-Options","DENY");self.send_header("Referrer-Policy","no-referrer")
        self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        if extra:
            for k,v in extra.items(): self.send_header(k,v)
        self.end_headers()

    def send_bytes(self,data,ctype,status=200):
        self.send_headers(status,ctype,len(data));self.wfile.write(data)

    def send_json(self,data,status=200):
        self.send_bytes(json.dumps(data,ensure_ascii=False,allow_nan=False).encode(),"application/json; charset=utf-8",status)

    def authorized(self,api):
        host=self.headers.get("Host","").lower()
        # Strict Host and Origin prevent other websites and DNS rebinding from controlling local tasks.
        if host not in (f"127.0.0.1:{self.server.server_port}",f"localhost:{self.server.server_port}"): return False
        if self.headers.get("Origin") not in (None,"http://"+host):return False
        if self.headers.get("Sec-Fetch-Site") == "cross-site": return False
        return not api or hmac.compare_digest(self.headers.get("X-RedAlpha-Token", ""),self.server.token)

    def body(self):
        if not self.headers.get("Content-Type", "").startswith("application/json"):raise ValueError("需要 JSON 请求")
        try: length=int(self.headers.get("Content-Length",0))
        except ValueError:raise ValueError("请求长度错误")
        if not 0<length<=512*1024:raise ValueError("请求过大或为空")
        return json.loads(self.rfile.read(length),parse_constant=lambda x:(_ for _ in ()).throw(ValueError("非有限数字")))

    def do_GET(self):
        url=urlsplit(self.path);api=url.path.startswith("/api/")
        if not self.authorized(api): self.send_json({"error":"只允许本机受信控制台访问"},403);return
        s=self.server.service; args=parse_qs(url.query); q=lambda k:args.get(k,[""])[0]
        try:
            if url.path=="/health":
                self.send_json({"product":PRODUCT,"version":VERSION,"instance":self.server.instance,"ready":True});return
            if url.path in ("/","/index.html"):
                data=(self.server.static/"index.html").read_text(encoding="utf-8").replace("__REDALPHA_TOKEN__",self.server.token)
                self.send_bytes(data.encode(),"text/html; charset=utf-8");return
            if url.path in ("/boot.js","/app.js","/app.css","/logo.svg"):
                p=self.server.static/url.path[1:];types={".js":"text/javascript; charset=utf-8",".css":"text/css; charset=utf-8",".svg":"image/svg+xml"}
                self.send_bytes(p.read_bytes(),types[p.suffix]);return
            if url.path=="/api/bootstrap": self.send_json({"settings":settings_or_default(s.paths),"defaults":defaults(s.paths.project),"state":s.snapshot(),"models":model_catalog(s.paths),"tasks":TASKS});return
            if url.path=="/api/snapshot":self.send_json(s.snapshot());return
            if url.path=="/api/models":self.send_json(model_catalog(s.paths));return
            if url.path=="/api/run":self.send_json(s.run_detail(q("ref")));return
            if url.path=="/api/job":self.send_json(s.job_detail(q("id")));return
            if url.path=="/api/artifacts":self.send_json(s.artifacts());return
            if url.path=="/api/report":
                p,item=s.artifact(q("ref"))
                if p.suffix!=".json" or item["kind"] not in ("report","result","metadata","replay","export"):raise ValueError("该文件不是可查看的 JSON 报告")
                self.send_json(s.preview(read_json(p)));return
            if url.path=="/api/download":
                p,item=s.artifact(q("ref"));kind=mimetypes.guess_type(p.name)[0] or "application/octet-stream"
                disposition="attachment; filename=\"redalpha-output"+p.suffix.replace('"','')+"\"; filename*=UTF-8''"+quote(p.name,safe="")
                with p.open("rb") as f:
                    size=os.fstat(f.fileno()).st_size;self.send_headers(200,kind,size,{"Content-Disposition":disposition})
                    shutil.copyfileobj(f,self.wfile,length=1024*1024)
                return
            self.send_json({"error":"页面不存在"},404)
        except (ValueError,KeyError,TypeError,OSError) as e:
            LOGGER.warning("GET %s: %s",url.path,type(e).__name__)
            try:self.send_json({"error":str(e)},400)
            except OSError:pass
        except Exception:
            LOGGER.exception("GET %s unexpected failure",url.path)
            try:self.send_json({"error":"控制台处理请求失败，请查看 gui_data/startup.log"},500)
            except OSError:pass

    def do_POST(self):
        if not self.authorized(True):self.send_json({"error":"请求没有本机控制权限"},403);return
        s=self.server.service
        try:
            data=self.body()
            if not isinstance(data,dict):raise ValueError("请求格式无效")
            if self.path=="/api/settings":
                clean=normalize_settings(data.get("settings"),s.paths.project);atomic_json(s.paths.settings,clean)
                self.send_json({"saved":True,"resource":s.resource_status(clean["resource"],wait=.3)});return
            if self.path=="/api/jobs/start":self.send_json(s.start(data),201);return
            if self.path=="/api/jobs/cancel":self.send_json(s.cancel(data.get("id")));return
            if self.path=="/api/pick":
                kind=data.get("kind")
                if kind not in ("directory","model"):raise ValueError("不支持的选择器")
                p=subprocess.run([s.paths.interpreter(),"-m","redalpha.gui_picker",kind],cwd=s.paths.project,encoding="utf-8",errors="replace",capture_output=True,timeout=120)
                if p.returncode:raise ValueError(p.stderr.strip() or "文件对话框不可用，请手工输入路径")
                self.send_json({"path":p.stdout.strip()});return
            if self.path=="/api/open-directory":
                target=s.paths.data if data.get("target")=="data" else s.paths.project if data.get("target")=="project" else s.paths.run(data.get("ref"))
                if not target.is_dir():raise ValueError("目录尚未创建")
                if os.name=="nt":os.startfile(str(target))
                else:
                    opener=shutil.which("open" if sys.platform=="darwin" else "xdg-open")
                    if not opener or (sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))):raise ValueError("本环境没有桌面文件管理器："+str(target))
                    subprocess.Popen([opener,str(target)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                self.send_json({"opened":True});return
            if self.path=="/api/shutdown":
                if data.get("confirmed") is not True:raise ValueError("请确认关闭控制台")
                self.send_json({"closed":True,"message":"后台任务不被强制终止；可重新打开控制台"});threading.Thread(target=self.server.shutdown,daemon=True).start();return
            self.send_json({"error":"操作不存在"},404)
        except (ValueError,KeyError,TypeError,OSError,subprocess.SubprocessError) as e:
            LOGGER.warning("POST %s: %s",urlsplit(self.path).path,type(e).__name__)
            try:self.send_json({"error":str(e)},400)
            except OSError:pass
        except Exception:
            LOGGER.exception("POST %s unexpected failure",urlsplit(self.path).path)
            try:self.send_json({"error":"控制台处理请求失败，请查看 gui_data/startup.log"},500)
            except OSError:pass


def local_probe(origin: str, instance: str | None, *, full=False, timeout=10.0):
    """Readiness check via direct loopback HTTP (does not use system proxy settings)."""
    u=urlsplit(origin)
    if not re.fullmatch(r"http://127\.0\.0\.1:\d{1,5}",origin) or not u.port or u.port>65535:
        raise ValueError("本机服务地址无效")
    def get(path,headers=None):
        client=HTTPConnection("127.0.0.1",u.port,timeout=timeout)
        try:
            client.request("GET",path,headers=headers or {});res=client.getresponse();body=res.read(8*1024*1024)
            if res.status!=200:raise RuntimeError(f"本机 HTTP {path} 返回 {res.status}")
            return body
        finally:client.close()
    health=json.loads(get("/health"))
    if not isinstance(health,dict) or health.get("product")!=PRODUCT or health.get("ready") is not True or (instance and health.get("instance")!=instance):
        raise RuntimeError("该端口不是当前赤潮控制台服务")
    if full:
        html=get("/").decode("utf-8");match=re.search(r'<meta name="app-token" content="([^"]+)"',html)
        if not match or match[1]=="__REDALPHA_TOKEN__":raise RuntimeError("本机页面会话未正确初始化")
        for path in ("/boot.js","/app.js","/app.css"):get(path)
        data=json.loads(get("/api/bootstrap",{"X-RedAlpha-Token":match[1]}))
        if not all(k in data for k in ("settings","state","models")):raise RuntimeError("初始化数据接口未就绪")
    return {"ready":True,"version":health["version"],"url":origin,"checked_bootstrap":full}


def open_browser(origin):
    """Browser launch may block on Windows/Linux; never put it in the serving thread."""
    def go():
        try:
            if not webbrowser.open(origin):LOGGER.warning("未自动打开浏览器；请在浏览器地址栏访问 %s",origin)
        except Exception:LOGGER.exception("自动打开浏览器失败；请手工访问控制台地址")
    threading.Thread(target=go,daemon=True,name="open-browser").start()


def start_http(server):
    t=threading.Thread(target=server.serve_forever,kwargs={"poll_interval":.2},daemon=True,name="gui-http")
    t.start();return t


def stop_http(server,t):
    if t.is_alive():server.shutdown()
    server.server_close();t.join(timeout=3)


def diagnose(paths: Paths):
    checks={"version":VERSION,"python":sys.version.split()[0],"platform":sys.platform,
            "node_installed":bool(shutil.which("node")),"project":str(paths.project),"tested_utc":utc(),"game_started":False}
    try:
        with TemporaryDirectory(prefix="redalpha-gui-check-") as d:
            # No training, no user resource directory, no overwriting existing runs.
            server=AppServer(Service(Paths(paths.project,Path(d))),0);t=start_http(server)
            try:checks.update(local_probe(server.origin,server.instance,full=True))
            finally:stop_http(server,t)
        LOGGER.info("GUI 自检成功：静态资源、HTTP、会话及初始化接口通过（没有训练游戏）")
        result=0
    except Exception as e:
        checks.update(ready=False,error=str(e));LOGGER.exception("GUI 自检失败");result=1
    atomic_json(paths.data/"startup_check.json",checks)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=f"赤潮 V{VERSION} 本地图形控制台");p.add_argument("--port",type=int,default=8765)
    p.add_argument("--data",type=Path,default=PROJECT/"gui_data");p.add_argument("--no-browser",action="store_true")
    p.add_argument("--diagnose",action="store_true",help="仅做本机 GUI 连通性自检，不启动训练")
    args=p.parse_args(argv)
    if not 0<=args.port<=65535:p.error("端口必须在 0～65535")
    paths=Paths(PROJECT,args.data)
    try:setup_log(paths)
    except OSError as e:print("无法创建程序工作目录："+str(e),file=sys.stderr,flush=True);return 1
    LOGGER.info("赤潮 GUI V%s | Python %s | %s",VERSION,sys.version.split()[0],sys.platform)
    if args.diagnose:return diagnose(paths)
    service=Service(paths)
    with ExitStack() as stack:
        try:stack.enter_context(file_lock(paths.data/"gui.lock"))
        except OSError:
            previous=read_json(paths.data/"server.json",{})
            try:
                if not previous.get("instance"):raise RuntimeError("未找到当前服务标识")
                local_probe(previous.get("url",""),previous["instance"],timeout=3)
                LOGGER.info("已核验现有本机控制台：%s",previous["url"])
                if not args.no_browser:
                    # This is an already serving instance; opening in this short-lived
                    # launcher cannot interfere with its HTTP serving thread.
                    webbrowser.open(previous["url"])
                return 0
            except Exception:
                LOGGER.exception("控制台锁被占用，但现有服务未通过核验；未启动重复服务或删除运行锁")
                return 1
        server=None;t=None
        try:
            try:server=AppServer(service,args.port)
            except FileNotFoundError:raise
            except OSError:
                LOGGER.warning("指定端口 %s 无法绑定，尝试系统分配的本机端口",args.port)
                server=AppServer(service,0)
            t=start_http(server)
            # The HTTP loop is already serving before checking readiness or opening a browser.
            local_probe(server.origin,server.instance,full=True)
            atomic_json(paths.data/"server.json",{"url":server.origin,"pid":os.getpid(),"started":utc(),"instance":server.instance,"version":VERSION})
            LOGGER.info("本机服务已就绪：%s",server.origin)
            print("请在浏览器访问上述本机地址。不要直接打开 index.html。关闭浏览器不会主动暂停训练。",flush=True)
            if not args.no_browser:open_browser(server.origin)
            while t.is_alive():t.join(timeout=.5)
            return 0
        except KeyboardInterrupt:return 0
        except Exception:LOGGER.exception("控制台启动或初始化失败；请运行 GUI 自检");return 1
        finally:
            if server is not None and t is not None:stop_http(server,t)


if __name__=="__main__": raise SystemExit(main())
