"""Detached allowlisted GUI task runner. No arbitrary shell or model input execution."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import importlib.metadata as md
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import traceback
from uuid import uuid4
import zipfile

from .gui_common import (PROJECT, RULES, Paths, actor_spec, atomic_json, file_lock, model_catalog,
                         model_file, normalize_settings, read_json, safe_name, sha256, utc)


class Cancelled(Exception): pass


class Job:
    def __init__(self, paths: Paths, key: str):
        self.paths, self.dir, self.key = paths, paths.job(key), key
        self.request=read_json(self.dir/"request.json")
        if not isinstance(self.request,dict): raise ValueError("任务资料无效")
        self.state={"id":key,"kind":self.request["kind"],"title":self.request["title"],
                    "run_ref":self.request.get("run_ref"),"status":"running","phase":"准备任务",
                    "created":self.request["created"],"pid":os.getpid(),"message":"已连接后台工作进程"}
        self.lock=threading.Lock(); self.finished=threading.Event()

    def update(self, **extra):
        with self.lock:
            self.state.update(extra,updated=utc())
            atomic_json(self.dir/"status.json", self.state)

    def heartbeat(self):
        while not self.finished.wait(3):
            self.update()

    def cancelled(self): return (self.dir/"CANCEL").is_file()

    def check(self):
        if self.cancelled(): raise Cancelled()

    def message(self, value):
        print(value,flush=True)
        self.update(message=str(value),phase="地图预检")

    def result(self, result):
        atomic_json(self.dir/"result.json",result)
        return self.paths.ref(self.dir/"result.json")


def game_config(s: dict, *, formal=False, previous=None):
    from .core import GameConfig
    values=dict(previous if previous is not None else s["formal_game" if formal else "game"])
    values["mix_dir"]=str(Path(s["resource"]["mix_dir"]).expanduser().resolve()) if s["resource"]["mix_dir"] else ""
    values["node"]="node"  # GUI uses the installed Node runtime, never arbitrary executable arguments.
    values["maps"]=tuple(values["maps"])
    game=GameConfig(**values)
    game.validate(require_assets=False)
    return game


def formal_config(paths: Paths, s: dict, previous=None, state=None):
    from .evolution_plan import EvolutionPlan
    game=game_config(s,formal=True,previous=previous.get("game") if previous else None)
    values=dict(previous["evolution"] if previous else s["evolution"])
    if previous:
        old=values.pop("seed_checkpoint", "")
        expected=state["seed_sha256"]
        # Resume requires the same initial seed content even if the project has moved.
        candidates=[m for m in model_catalog(paths) if m["sha256"]==expected and m["backend"]=="chrono"]
        if not candidates: raise ValueError("续训缺少原启动种子，请先导入同一模型及元数据")
        match=next((m for m in candidates if str(paths.resolve(m["ref"]))==old),candidates[0])
        values["seed_checkpoint"]=str(model_file(paths,match["ref"],"chrono"))
    else:
        ref=values.pop("seed_model")
        values["seed_checkpoint"]=str(paths.resolve(ref) if ref=="p:runs/chrono_v2/best.zip" else model_file(paths,ref,"chrono"))
    for key in ("validation_maps","holdout_maps","validation_opponents"): values[key]=tuple(values[key])
    plan=EvolutionPlan(**values); plan.validate(game)
    return game,plan


def authorized(game, s):
    if game.backend=="chrono":
        from .formal_assets import asset_manifest
        return asset_manifest(game.mix_dir,confirmed=s["resource"]["confirmed"])
    return None


def training_config(paths, s, game, previous=None):
    from .trainer import TrainConfig
    values=dict(previous if previous is not None else s["training"])
    # Older saved CLI runs already contain resolved local model paths; convert only
    # model files that the GUI's trusted catalog actually knows about.
    def resolve(value, curriculum=False):
        if value == "supalosa": return actor_spec(paths, value, game.backend)
        if value in RULES or (curriculum and value in ("mixed","curriculum","curriculum-supalosa")): return value
        if not value.startswith(("p:","d:")):
            value=paths.ref(Path(value))
        return actor_spec(paths,value,game.backend,curriculum=curriculum)
    values["opponent"]=resolve(values["opponent"],True)
    values["eval_opponents"]=tuple(resolve(x) for x in values["eval_opponents"])
    values["eval_maps"]=tuple(values["eval_maps"])
    spec=TrainConfig(**values); spec.validate()
    return spec


def diagnostics(paths: Paths):
    names=("numpy","gymnasium","torch","stable-baselines3","sb3-contrib","rich","matplotlib","onnx","onnxruntime")
    packages=[]
    for name in names:
        try: version=md.version(name)
        except md.PackageNotFoundError: version=None
        packages.append({"name":name,"version":version,"ok":version is not None})
    cuda=False; devices=[]; torch_error=None
    try:
        import torch
        from .devices import probe
        gpu=probe()
        cuda=gpu["available"]
        if cuda: devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as e: torch_error=str(e)
    node=shutil.which("node"); node_version=None
    if node:
        try: node_version=subprocess.run([node,"--version"],capture_output=True,text=True,timeout=10,check=True).stdout.strip()
        except (OSError,subprocess.SubprocessError): pass
    bridge=(paths.project/"bridge/dist/worker.js").is_file()
    deps=(paths.project/"bridge/node_modules/@chronodivide/game-api/package.json").is_file()
    result={"python":sys.version.split()[0],"interpreter":sys.executable,"cpu_count":os.cpu_count(),"cuda":cuda,
            "gpu_probe":locals().get("gpu"),"devices":devices,"torch_error":torch_error,"packages":packages,"node":node_version,
            "bridge_compiled":bridge,"bridge_dependencies":deps,"training_ready":all(x["ok"] for x in packages[:6]) and torch_error is None,
            "chrono_ready":bridge and deps and node_version is not None,
            "note":"依赖可用不代表原版资料和地图已经通过实战预检。"}
    for p in packages: print(p["name"],p["version"] or "未安装")
    print("CUDA:",cuda,"Node:",node_version,"桥接:",bridge,deps,flush=True)
    return result


def install(job: Job, kind: str):
    project=job.paths.project
    def command(args, cwd=project):
        job.check(); job.update(phase="依赖安装",message="正在执行预设安装步骤（仅在本步骤结束后取消）")
        print("执行依赖步骤:"," ".join(map(str,args)),flush=True)
        subprocess.run([str(x) for x in args],cwd=cwd,check=True,stdin=subprocess.DEVNULL)
    if kind in ("install_training","install_onnx"):
        venv_dir=project/".venv"
        venv_python=venv_dir/("Scripts/python.exe" if os.name=="nt" else "bin/python")
        if venv_dir.is_symlink():raise ValueError("拒绝修改指向其他位置的虚拟环境；请在本项目建立独立 .venv")
        if kind=="install_training" and not venv_dir.exists():
            command([sys.executable,"-m","venv",venv_dir])
        if not venv_python.is_file():raise ValueError("本项目 .venv 不完整，请先创建有效的训练环境；不会修改系统 Python")
        interpreter=str(venv_python)
        if kind=="install_training":
            command([interpreter,"-m","pip","install","torch==2.7.1","--index-url","https://download.pytorch.org/whl/cpu"])
            command([interpreter,"-m","pip","install","-r",project/"requirements.txt"])
        else:
            command([interpreter,"-m","pip","install","-r",project/"requirements-onnx.txt"])
    else:
        npm=shutil.which("npm")
        if not npm: raise RuntimeError("请先安装 Node.js 20+，重启程序后再构建桥接器")
        command([npm,"ci","--ignore-scripts","--no-audit","--no-fund"],project/"bridge")
        command([npm,"run","build"],project/"bridge")
    job.check()
    return {"finished":True,"message":"安装步骤已执行，重新运行环境检查确认实际可用性"}


def import_model(job: Job):
    from .policy import read_meta
    source=Path(job.request["model_path"]).expanduser().resolve()
    if job.request.get("trusted") is not True or source.suffix.lower()!=".zip": raise ValueError("需明确确认本人生成或可信来源 SB3 权重")
    meta=read_meta(source)
    digest=sha256(source)
    if digest!=meta.get("sha256"): raise ValueError("模型 SHA-256 与配套元数据不一致")
    job.check(); dest=job.paths.data/"models"/("model_"+digest[:20]+".zip")
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if sha256(dest)!=digest: raise ValueError("已有同名模型校验失败，不覆盖")
    else:
        tmp=dest.with_name("."+dest.name+"."+uuid4().hex+".tmp")
        shutil.copyfile(source,tmp)
        if sha256(tmp)!=digest: raise ValueError("复制后的模型哈希不一致")
        atomic_json(dest.with_suffix(".meta.json"),meta); tmp.replace(dest)
    if not dest.with_suffix(".meta.json").is_file(): atomic_json(dest.with_suffix(".meta.json"),meta)
    return {"model":job.paths.ref(dest),"sha256":digest,"message":"模型与元数据已导入；仅验证一致性，不证明未知模型安全"}


def process_exists(pid: int) -> bool:
    if type(pid) is not int or pid<=0:raise ValueError("残留锁 PID 无效")
    if os.name!="nt":
        try:os.kill(pid,0);return True
        except ProcessLookupError:return False
        except PermissionError:return True
    import ctypes
    from ctypes import wintypes
    k=ctypes.WinDLL("kernel32",use_last_error=True)
    k.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];k.OpenProcess.restype=wintypes.HANDLE
    k.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];k.WaitForSingleObject.restype=wintypes.DWORD
    k.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=k.OpenProcess(0x00100000,False,pid)  # query/wait only; no terminate access
    if not handle:
        if ctypes.get_last_error()==87:return False
        return True  # uncertain or access denied: fail closed
    try:return k.WaitForSingleObject(handle,0)!=0
    finally:k.CloseHandle(handle)


def recover_stale_lock(job: Job):
    from .evolution_store import load_state,validated_checkpoint
    root=job.paths.run(job.request["run_ref"]);path=root/".evolution.lock"
    if not path.is_file():raise ValueError("该运行没有残留锁")
    content=path.read_bytes();meta=read_json(path)
    if not isinstance(meta,dict) or not meta.get("token"):raise ValueError("锁记录不完整，无法自动核验")
    if process_exists(meta.get("pid")):raise ValueError("锁对应的进程可能仍在运行，拒绝自动恢复")
    state=load_state(root);cfg=read_json(root/"plan.json")
    if not cfg:raise ValueError("缺少原正式计划，无法核验恢复")
    ev=cfg["evolution"]
    validated_checkpoint(root,state,state["signature"],int(ev["workers"])*int(ev["n_steps"]),int(ev["target_new_steps"]))
    job.check()
    if path.read_bytes()!=content or process_exists(meta["pid"]):raise ValueError("锁或进程状态发生变化，拒绝恢复")
    backup=path.with_name(".evolution.lock.recovered."+uuid4().hex[:10]);path.rename(backup)
    return {"restored":True,"checkpoint_verified":True,"committed_new_steps":state["committed_new_steps"],
            "message":"已确认旧进程不存在，残留锁已保留备份。现在可执行正式续训。"}


def task(job: Job):
    request=job.request; kind=request["kind"]; paths=job.paths
    s=normalize_settings(request["settings"],paths.project)
    job.check()
    if kind=="diagnostics": return diagnostics(paths)
    if kind in ("install_training","install_onnx","build_bridge"): return install(job,kind)
    if kind=="import_model": return import_model(job)
    if kind=="recover_lock": return recover_stale_lock(job)
    if kind in ("verify_model","export_onnx","bundle_model"):
        from .policy import read_meta
        p=model_file(paths,request["model"]); meta=read_meta(p)
        digest=sha256(p)
        if digest!=meta.get("sha256"): raise ValueError("模型哈希不一致")
        if kind=="verify_model": return {"verified":True,"model":paths.ref(p),"sha256":digest,"metadata":meta}
        dst=paths.exports/(p.stem+"_"+job.key[:8]); dst.mkdir(parents=True,exist_ok=False)
        job.check(); job.update(phase="模型导出",message="校验权重并生成文件")
        if kind=="export_onnx":
            from .export import export_onnx
            out=export_onnx(str(p),dst/"policy.onnx")
            return {"files":[paths.ref(out),paths.ref(out.with_name(out.name+".meta.json")),paths.ref(dst/"value.onnx")],"model":paths.ref(p)}
        out=dst/"checkpoint_bundle.zip"
        with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
            z.write(p,p.name); z.write(p.with_suffix(".meta.json"),p.with_suffix(".meta.json").name)
        return {"files":[paths.ref(out)],"model":paths.ref(p)}
    if kind=="plot":
        from .plot import plot_run
        root=paths.run(request["run_ref"])
        out=paths.exports/("curve_"+job.key[:8]+".png")
        plot_run(root,out)
        return {"files":[paths.ref(out)],"run_ref":request["run_ref"]}
    if kind.startswith("formal_"):
        from .evolution import launch, inspect_seed, show_plan
        from .formal_assets import asset_manifest, preflight_maps
        from .league_system import STAGES
        from .formal_eval import PauseRequested
        resumed=kind=="formal_resume"
        root=paths.run(request["run_ref"]) if kind in ("formal_start","formal_resume") else None
        if resumed:
            previous=read_json(root/"plan.json"); state=read_json(root/"evolution_state.json")
            if not previous or not state: raise ValueError("缺少可恢复的正式计划和检查点")
            game,plan=formal_config(paths,s,previous,state)
        else: game,plan=formal_config(paths,s)
        if kind=="formal_plan":
            if not Path(plan.seed_checkpoint).is_file():
                return {**plan.summary(game),"seed_steps":None,"verified_maps":False,"note":"尚无 v2 种子，请先训练或选择 chrono v2 模型"}
            meta=inspect_seed(game,plan)
            show_plan(game,plan)
            return {**plan.summary(game),"seed_steps":meta["num_timesteps"],"stages":[asdict(x) for x in STAGES],"verified_maps":False,"note":"仅计划核验，未启动真实游戏"}
        job.update(phase="真实资源与地图预检",message="检查完整资源、实际地图与双方开局")
        try:
            if kind=="formal_preflight":
                assets=asset_manifest(game.mix_dir,confirmed=s["resource"]["confirmed"])
                return preflight_maps(game,plan,assets,progress=job.message,cancel_check=job.check)
            return launch(game,plan,root,confirmed=s["resource"]["confirmed"],resume=resumed,stop_requested=job.cancelled)
        except PauseRequested as e: raise Cancelled() from e
    if kind in ("train","legacy_resume"):
        from .trainer import train, TrainingPaused
        root=paths.run(request["run_ref"])
        resume=""
        if kind=="legacy_resume":
            old=read_json(root/"run.json"); progress=read_json(root/"status.json"); metadata=read_json(root/"latest.meta.json")
            if not old or not progress or not metadata or not (root/"latest.zip").is_file(): raise ValueError("普通续训需要完整 latest 检查点和运行状态")
            game=game_config(s,previous=old["game"])
            original=dict(old.get("effective_training",old["training"]))
            remaining=int(progress["goal"])-int(metadata["num_timesteps"])
            if remaining<=0: raise ValueError("该运行已达到原目标；选择模型继续训练并创建新运行")
            original.update(steps=remaining,bc_episodes=0)
            spec=training_config(paths,s,game,original)
            resume=str(model_file(paths,paths.ref(root/"latest.zip"),game.backend))
        else:
            game=game_config(s); spec=training_config(paths,s,game)
            if request.get("model"): resume=str(model_file(paths,request["model"],game.backend))
        authorized(game,s); job.check()
        job.update(phase="PPO 训练",message="真实运行状态将从训练记录读取")
        try: return train(game,spec,root,resume,external_stop=job.cancelled)
        except TrainingPaused as e: raise Cancelled() from e
    if kind in ("doctor","maps"):
        from .backend import ChronoBackend
        from .cli import doctor
        game=game_config(s,formal=request.get("formal",False))
        if kind=="maps":
            if game.backend!="chrono": raise ValueError("请先选择真实游戏环境")
            authorized(game,s); job.check()
            engine=ChronoBackend(game)
            try: return {"backend":"chrono","maps":engine.maps,"engine":engine.hello["engine"],"note":"仅实际列举；地图适用性仍需预检"}
            finally: engine.close()
        if game.backend=="chrono" and game.mix_dir: authorized(game,s)
        job.check(); doctor(game)
        return {"passed":True,"backend":game.backend,"bridge_only":game.backend=="chrono" and not game.mix_dir,
                "note":"请查看实际自检日志；无资源的桥接握手不代表游戏地图可用"}
    if kind in ("benchmark","match","tournament","demo"):
        from dataclasses import replace
        from .evaluate import evaluate,tournament,EvaluationPaused
        from .policy import get_actor
        from .display import one_match,show_report,show_leaderboard
        import torch
        torch.set_num_threads(1)
        game=game_config(s)
        e=s["evaluation"]; matches=e["matches"]; seed=e["seed"]
        if not 1<=matches<=200 or not 0<=seed<2**31-100000: raise ValueError("评估局数 1～200，随机种子范围无效")
        if kind=="demo":
            game=replace(game,backend="toy",mix_dir="",maps=("mp06t2.map",),opening="learn",max_minutes=2.0,balanced_cycle=False)
            actor="rule:balanced"; opponents=["rule:rush","rule:defense"]; matches=1
        else:
            author=authorized(game,s); job.check()
            actor=actor_spec(paths,e["actor"],game.backend) if kind!="tournament" else ""
            opponents=[actor_spec(paths,x,game.backend) for x in e["opponents"]] if kind!="tournament" else []
        if kind=="match":
            if len(opponents)!=1: raise ValueError("单局对战需选择且仅选择一个对手")
            matches=1
        if kind=="tournament":
            players=[actor_spec(paths,x,game.backend) for x in e["players"]]
            if not 2<=len(players)<=24 or len(set(players))!=len(players): raise ValueError("联赛需2～24个不重复选手")
            goal=len(players)*(len(players)-1)//2*matches
        else:
            if not opponents or len(set(opponents))!=len(opponents): raise ValueError("请选择不重复的评估对手")
            goal=len(opponents)*matches
        job.update(phase="游戏对战评估",message="正在运行选定对局",eval_done=0,eval_total=goal)
        count=0
        def progress(row):
            nonlocal count
            count+=1; one_match(row); job.update(eval_done=count,eval_total=goal,message=f"已完整结束 {count}/{goal} 局")
        try:
            if kind=="tournament":
                out=tournament(game,players,matches,seed,job.dir/"league.json",progress,stop_requested=job.cancelled)
                show_leaderboard(out); return out
            replay=str(job.dir/"replays") if e["replay"] and kind!="demo" else ""
            player=get_actor(actor,game.backend)
            if hasattr(player,"model"):
                player.strategy=e["strategy"]
                player.search=e["search"]
            out=evaluate(player,game,opponents,matches,seed,replay,progress,stop_requested=job.cancelled)
            from .evaluate import save_report
            save_report(job.dir/"evaluation.json",out)
            show_report(out);return out
        except EvaluationPaused as ex: raise Cancelled() from ex
    raise ValueError("不支持的图形界面任务")


def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument("--data",type=Path,required=True); p.add_argument("--job",required=True)
    args=p.parse_args(argv); job=Job(Paths(PROJECT,args.data),args.job)
    try:
        with file_lock(job.paths.data/"worker.lock"):
            job.update()
            thread=threading.Thread(target=job.heartbeat,daemon=True); thread.start()
            try:
                result=task(job)
                ref=job.result(result)
                status="paused" if isinstance(result,dict) and result.get("status")=="paused" else "completed"
                job.update(status=status,phase="已安全暂停" if status=="paused" else "任务完成",result=ref,message="运行结果已保存")
                return 0
            except Cancelled:
                job.update(status="cancelled",phase="已取消",message="未发布未完成评估或正式训练计数")
                return 0
            except Exception as e:
                traceback.print_exc()
                job.update(status="failed",phase="任务失败",message=str(e)[:4000]);return 1
            finally:
                job.finished.set();thread.join(timeout=4)
    except OSError:
        job.update(status="failed",phase="后台繁忙",message="无法获取单任务工作锁")
        return 1


if __name__=="__main__": raise SystemExit(main())
