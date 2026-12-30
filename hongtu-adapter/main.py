import logging
import secrets
import threading
import time
from collections import deque

import perception as v
from executor import Executor, VerificationFailure
from executor_notebook import Notebook
from archive import Archive
from policy import Policy, models
from schema import ACTION_LABELS, N_ACTIONS

INTERVAL = 3


class Controller:
    def __init__(self, directory=None):
        self.archive = Archive(directory or v.ROOT/'logs')
        self.executor_notebook = Notebook()
        self.failures = 0
        self.sample_lock = threading.Lock()
        self.intel = {}
        self.snapshot = self.executor_notebook.snapshot()
        self.pending = None
        self.alarm = ''
        self.focused = False
        self.logs = deque(maxlen=100)
        self.executor = Executor(self.log)
        self.lock = self.executor.lock
        self.state = 'idle'
        self.score = [0, 0]
        self.platform, self.window, self.title = False, None, '检测中'
        self.summary = '等待内存采样'
        self.memory = v.memory_sensor.poll(None)[1]
        self.gaps = v.aggregate({})[1]
        self.name, self.live, self.ticket = '', False, ''
        self.policy_label = '待加载'
        self.bound = None

    def log(self, message):
        self.logs.append(time.strftime('%H:%M:%S ') + message)
        logging.info(message)

    def stop(self, state='estop'):
        requested = time.time()
        with self.lock:
            self.executor.stop()
            stopped = time.time()
            self.ticket = ''
            self.state = 'estop' if self.executor.held else state
            self.focused = False
            if state == 'estop':
                self.log(f'急停 requested={requested:.6f} stopped={stopped:.6f}')
            self.record('中止')
            if state == 'estop' and self.archive.active:
                self.archive.write('estop', requested=requested, stopped=stopped)
            self.log(self.state + (' 释放失败，请再次急停' if self.executor.held else ''))

    def command(self, op, name='', live=False, ticket='', consent=False, timeout=False):
        if op == 'estop':
            self.stop()
            return {}
        if op in ('arm', 'confirm'):
            if consent is not True:
                raise ValueError('请勾选对手已知情同意')
            with self.lock:
                target = self.window
                generation = self.executor.generation
                real = self.live if op == 'confirm' else live is True
            # Never hold the input lock during process I/O.
            if target:
                _, status = v.memory_sensor.poll(target)
                if status.get('version_mismatch') or (real and status['sensor'] != '正常'):
                    self.memory = status
                    raise ValueError(status.get('error') or '内存未连接')
        with self.lock:
            if op in ('arm', 'confirm'):
                if target != self.window or generation != self.executor.generation:
                    raise ValueError('窗口或状态已变化')
                if max(self.score) >= 3:
                    raise ValueError('系列赛已结束')
            if op == 'pause' and self.state in ('armed', 'running'):
                self.stop('paused')
            elif op == 'reset' and self.state == 'estop':
                self.stop('idle')
            elif op == 'arm' and self.state in ('idle', 'paused'):
                if name and name not in models():
                    raise ValueError('无此模型')
                if live is True and not (self.platform and self.window):
                    raise ValueError('未检测到平台和游戏窗口')
                self.name, self.live = name, live is True
                self.bound = self.window
                self.state = 'armed'
                self.ticket = secrets.token_urlsafe()
                self.log('等待二次确认')
                return {'ticket': self.ticket}
            elif op == 'confirm' and self.state == 'armed' and ticket and ticket == self.ticket:
                if self.live and (self.bound != self.window or not self.platform):
                    raise ValueError('窗口已变化，请暂停后重试')
                self.archive.start()
                self.archive.write('start', model=self.name, live=self.live, score=self.score)
                self.ticket = ''
                self.failures, self.alarm = 0, ''
                self.executor.window = self.bound
                self.executor.dry = not self.live
                self.state = 'running'
                self.policy_label = '加载中'
                self.log('确认接管，等待游戏前台' if self.live else '开始模拟')
            elif op in ('win', 'loss'):
                if max(self.score) >= 3:
                    raise ValueError('系列赛已结束')
                if self.state in ('running', 'armed'):
                    self.stop('paused')
                score = self.score.copy()
                score[int(op == 'loss')] += 1
                self.archive.finish(op, timeout is True, score)
                self.score = score
                self.executor_notebook = Notebook()
                self.snapshot = self.executor_notebook.snapshot()
                self.log(f'BO5 {self.score}')
            elif op == 'clear' and not self.archive.active and self.state != 'armed':
                self.score = [0, 0]
            else:
                raise ValueError('当前状态不允许此操作')
            return {}

    def status(self):
        with self.lock:
            return dict(state=self.state, notebook=self.snapshot,
                        paths=self.archive.paths.copy(), alarm=self.alarm, interval=INTERVAL,
                        pid=self.window[1] if self.window else '未连接', platform='在线' if self.platform else '未检测到',
                        game=self.title, **self.memory,
                        executor='模拟 / 禁发' if self.executor.dry else '已授权 · 仅前台',
                        score=self.score.copy(), logs=list(self.logs), summary=self.summary,
                        gaps=self.gaps, models=models(), policy=self.policy_label)

    def sample(self, window):
        with self.sample_lock:
            raw, vector, gaps, status = v.observe(window, self.executor_notebook, self.intel)
            snapshot = self.executor_notebook.snapshot()
        with self.lock:
            self.snapshot = snapshot
            self.memory, self.gaps = status, gaps
            values = {k: n for k, n in raw.items() if k != 'grid'}
            if 'grid' in raw:
                values['4×4战力(我/敌)'] = [(raw['grid'].get(i), raw['grid'].get(i+1)) for i in range(0,192,12)]
            self.summary = f'已知 {226-len(gaps)}/226 · ' + (str(values) if values else '无可信数据')
            if status.get('unknown_types'):
                warning = '未知类型ID ' + ', '.join(status['unknown_types'])
                self.summary = warning + ' · ' + self.summary
                status['error'] = ' / '.join(filter(None, (status.get('error'), warning)))
        return vector, status

    def monitor(self):
        while True:
            try:
                platform, window, title = v.locate()
                with self.lock:
                    self.platform, self.window, self.title = platform, window, title
                    if self.state == 'running' and self.live and (
                            not platform or window != self.bound):
                        self.pause_alarm('平台或窗口变化')
                if self.state != 'running':
                    self.sample(window)
            except Exception as exc:
                self.stop()
                self.log(str(exc))
            time.sleep(3)

    def pause_alarm(self, reason):
        self.alarm = reason
        self.stop('paused')
        self.log(reason)

    def check_focus(self):
        with self.lock:
            if self.state == 'running' and self.live and self.focused and v.origin(self.bound) is None:
                self.pause_alarm('窗口失焦或分辨率变化')

    def record(self, result):
        if self.pending is not None:
            pending, self.pending = self.pending, None
            self.archive.write('decision', **pending, result=result)
            self.log(f"{pending['action_label']} 屏蔽 {pending['masked']} · {result}")

    def dispatch(self, action, mask, token, completed=False):
        with self.lock:
            if token != self.executor.generation or self.state != 'running':
                return
            self.pending = dict(action=action, action_label=ACTION_LABELS[action],
                                masked=mask.count(False), observation=self.summary)
        try:
            if self.live and 2 <= action <= 8:
                ready = self.executor.building_ready(action)
                if ready is False or (ready is None and self.executor.pending_build == action):
                    with self.lock:
                        if token == self.executor.generation:
                            self.record('生产中，等待' if ready is False else '生产状态未知，未发送')
                    return
                completed = ready is True
            self.executor.execute(action, token, completed)
        except VerificationFailure as exc:
            with self.lock:
                if token == self.executor.generation:
                    self.record(str(exc))
                    self.failures += 1
                    if self.failures >= 3:
                        self.pause_alarm('连续执行失败 3 次')
        else:
            with self.lock:
                if token == self.executor.generation:
                    self.record('模拟' if not self.live else '成功' if action else '等待')
                    if action:
                        self.failures = 0

    def watchdog(self):
        while True:
            if v.user.GetAsyncKeyState(0x7B) & 0x8000 and self.state != 'estop':
                self.stop()
            self.check_focus()
            time.sleep(.025)

    def loop(self):
        last, due = None, 0
        while True:
            time.sleep(.05)
            with self.lock:
                if self.state != 'running':
                    continue
                token = self.executor.generation
                live, window, name = self.live, self.bound, self.name
            stage = '策略'
            try:
                if last != token:
                    policy = Policy(name)
                    last, due, focused = token, 0, False
                    deadline = time.monotonic() + 30
                    self.policy_label = policy.label
                    self.log(policy.label)
                stage = '窗口'
                if live and v.origin(window) is None:
                    if time.monotonic() > deadline and not focused:
                        raise RuntimeError('等待前台超时')
                    if focused:
                        raise RuntimeError('窗口失焦或分辨率变化')
                    self.summary = '请切回 1024×768 游戏窗口'
                    continue
                with self.lock:
                    if token != self.executor.generation:
                        continue
                    focused = self.focused = True
                if time.monotonic() < due:
                    continue
                due = time.monotonic() + INTERVAL
                stage = '感知'
                vector, status = self.sample(window)
                if (live and status['sensor'] != '正常') or status.get('version_mismatch'):
                    raise RuntimeError(status['error'] or '内存未连接')
                enabled = v.CAL['ready']
                mask = [i == 0 or not live or i in enabled for i in range(N_ACTIONS)]
                stage = '策略'
                action = policy.step(vector, mask)
                stage = '执行'
                self.dispatch(action, mask, token)
            except Exception as exc:
                with self.lock:
                    if token == self.executor.generation:
                        self.pause_alarm(f'{stage}异常 {exc}')
                        self.archive.write('error', stage=stage, detail=str(exc))


if __name__ == '__main__':
    from panel import serve
    logging.basicConfig(filename=v.ROOT/'adapter.log', encoding='utf8', level=logging.INFO,
                        format='%(asctime)s %(message)s')
    controller = Controller()
    for job in [controller.monitor, controller.loop] + ([controller.watchdog] if v.WIN else []):
        threading.Thread(target=job, daemon=True).start()
    try:
        serve(controller)
    finally:
        controller.stop()
