"""隔离的本地游戏进程、逐请求超时和明确的故障传播。"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import queue
import subprocess
import threading
from typing import Any

from .core import (
    Frame,
    GameConfig,
    PROJECT_ROOT,
    SCHEMA_ID,
    PROTOCOL,
    N_ACTIONS,
    FRAME_FEATURES,
    HISTORY,
    POLICY_FEATURES,
)
from .toy import ToyBackend


class BackendError(RuntimeError):
    pass


class ChronoBackend:
    name = "chrono"
    PREFIX = "REDALPHA\t"

    def __init__(self, config: GameConfig, *, init: bool = True):
        self.config = config
        self.proc: subprocess.Popen[str] | None = None
        self.messages: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self.logs: deque[str] = deque(maxlen=25)
        self.counter = 0
        self.frame: Frame | None = None
        bridge = PROJECT_ROOT / "bridge"
        worker = bridge / "dist" / "worker.js"
        if not worker.is_file():
            raise BackendError("未构建红警2桥接器。进入 bridge 执行 npm ci && npm run build")
        try:
            self.proc = subprocess.Popen(
                [config.node, str(worker)],
                cwd=str(bridge),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            self._output_thread = threading.Thread(target=self._stdout, daemon=True)
            self._error_thread = threading.Thread(target=self._stderr, daemon=True)
            self._output_thread.start()
            self._error_thread.start()
            self.hello = self.request("hello")
            if (
                self.hello.get("protocol"),
                self.hello.get("schema"),
                self.hello.get("actions"),
                self.hello.get("features"),
                self.hello.get("history"),
                self.hello.get("policy_features"),
            ) != (PROTOCOL, SCHEMA_ID, N_ACTIONS, FRAME_FEATURES, HISTORY, POLICY_FEATURES):
                raise BackendError("Python 与 Node v2 协议不匹配，请在 bridge 执行 npm run build")
            if self.hello.get("mode") != "offline-only" or not self.hello.get("engine"):
                raise BackendError("必须使用离线 v2 bridge")
            self.maps: list[str] = []
            if init:
                config.validate()
                result = self.request("init", mix_dir=str(Path(config.mix_dir).expanduser().resolve()))
                self.maps = result["maps"]
        except Exception:
            self.close()
            raise

    def _stdout(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                if not line.startswith(self.PREFIX):
                    self.logs.append(line.rstrip()[:500])
                    continue
                try:
                    self.messages.put(json.loads(line[len(self.PREFIX) :]))
                except json.JSONDecodeError:
                    self.logs.append("收到损坏的桥接 JSON")
        finally:
            self.messages.put(None)

    def _stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        for line in self.proc.stderr:
            self.logs.append(line.rstrip()[:500])

    def _error(self, detail: str) -> BackendError:
        tail = "\n".join(list(self.logs)[-8:])
        return BackendError(f"{detail}" + (f"\n桥接日志末尾:\n{tail}" if tail else ""))

    def request(self, method: str, **params: Any) -> Any:
        if self.proc is None or self.proc.poll() is not None or self.proc.stdin is None:
            raise self._error("红警2进程未运行")
        self.counter += 1
        try:
            self.proc.stdin.write(
                json.dumps(
                    {"id": self.counter, "method": method, "params": params},
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            self.proc.stdin.flush()
            message = self.messages.get(timeout=self.config.timeout)
        except (OSError, queue.Empty) as exc:
            # 不能把通信异常当作平局或奖励训练。
            self._terminate()
            raise self._error(f"红警2请求 {method} 失败或超时") from exc
        if message is None:
            raise self._error(f"红警2进程在 {method} 请求期间退出")
        if message.get("id") != self.counter:
            self._terminate()
            raise self._error("桥接请求编号不匹配")
        if message.get("ok") is not True:
            raise self._error(f"{method}: {message.get('error', '未知错误')}")
        return message["result"]

    def reset(self, spec: dict[str, Any]) -> Frame:
        if self.maps and spec["map_name"] not in self.maps:
            raise BackendError(f"地图 {spec['map_name']} 不在引擎列表中，先执行 maps 查看")
        self.frame = Frame.parse(self.request("reset", spec=spec))
        if self.frame.done:
            raise BackendError("游戏在首次决策前已经结束，请核对地图和游戏资源")
        return self.frame

    def rebase(self):
        self.frame = Frame.parse(self.request("rebase"))
        return self.frame

    def step(self, first: int, second: int) -> Frame:
        previous = self.frame
        self.frame = Frame.parse(self.request("step", actions=[int(first), int(second)]))
        if previous and not self.frame.done and self.frame.tick <= previous.tick:
            raise BackendError("真实游戏 tick 没有前进")
        return self.frame

    def save_replay(self, directory: Path) -> str:
        directory.mkdir(parents=True, exist_ok=True)
        return str(self.request("replay", directory=str(directory.resolve()))["path"])

    def map_info(self) -> dict[str, Any]:
        result = self.request("map_info")
        if not isinstance(result, dict) or type(result.get("ground_connected")) is not bool:
            raise BackendError("无法读取真实地图预检信息")
        return result

    def _terminate(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)

    def close(self) -> None:
        if self.proc is None:
            return
        # 先关闭 stdin 让 Node 顺序释放本局，不等待网络或无限的 RPC。
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._terminate()
        for reader in (getattr(self, "_output_thread", None), getattr(self, "_error_thread", None)):
            if reader is not None:
                reader.join(timeout=2)
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream is not None:
                stream.close()
        self.proc = None
        self.frame = None


def make_backend(config: GameConfig) -> ToyBackend | ChronoBackend:
    config.validate()
    return ToyBackend() if config.backend == "toy" else ChronoBackend(config)
