import ctypes as C
import threading
import time

import perception as vision
import receipt
from perception import CAL

# Bare tokens click, @ taps a key, + saves a group, / drags.
PLANS = (
    '', 'mcv @D',
    'build power', 'build refinery', 'build barracks', 'build factory',
    'build radar', 'build tech', 'support defense',
    'vehicles worker', 'inf soldier', 'vehicles tank', 'vehicles aa',
    'scout_unit scout', 'army0/army1 home @G', 'army0/army1 @A front',
    'army0/army1 home', 'repair damaged @ESC',
    'army0/army1 enemy', 'army0/army1 yard', 'army0/army1 plant',
    'army0/army1 generator', 'army0/army1 mine', 'army0/army1 truck',
    'army0/half +1 @A front', 'army0/half +1 @A truck right0/army1 +2 @A mine',
    'army0/army1 @A intercept', 'miner home', '@1 home', 'hurt home'
)
SELL = 'sell damaged @ESC'


def plan(action, completed=False):
    if not 0 <= action < len(PLANS):
        raise ValueError(action)
    steps = PLANS[action].split()
    if completed and 2 <= action <= 8:
        steps.append('place')
    return steps


def point(xy):
    if not all(type(a) is int and 0 <= a < b for a, b in zip(xy, CAL['size'], strict=True)):
        raise ValueError('坐标越界')
    return xy


class Mouse(C.Structure):
    _fields_ = [('x', C.c_long), ('y', C.c_long), ('data', C.c_uint),
                ('flags', C.c_uint), ('time', C.c_uint), ('extra', C.c_size_t)]


class Keyboard(C.Structure):
    _fields_ = [('vk', C.c_ushort), ('scan', C.c_ushort), ('flags', C.c_uint),
                ('time', C.c_uint), ('extra', C.c_size_t)]


class Data(C.Union):
    _fields_ = [('mouse', Mouse), ('key', Keyboard)]


class Input(C.Structure):
    _fields_ = [('kind', C.c_uint), ('data', Data)]


def send(event, value, window):
    u = vision.user
    packet = Input()
    if event == 'move':
        x, y = vision.origin(window)
        a, b = point(value)
        dx, dy = x+a-u.GetSystemMetrics(76), y+b-u.GetSystemMetrics(77)
        w, h = u.GetSystemMetrics(78), u.GetSystemMetrics(79)
        if not (0 <= dx < w and 0 <= dy < h):
            raise RuntimeError('超出桌面')
        packet.data.mouse = Mouse(int((dx+.5)*65536/w), int((dy+.5)*65536/h), 0, 0xC001)
    elif value == 'mouse':
        packet.data.mouse.flags = 2 if event == 'down' else 4
    else:
        packet.kind = 1
        packet.data.key = Keyboard({'CTRL':17, 'ESC':27}.get(value, ord(value[0])),
                                   0, 0 if event == 'down' else 2)
    if u.SendInput(1, C.byref(packet), C.sizeof(packet)) != 1:
        raise RuntimeError('SendInput 失败')


class VerificationFailure(RuntimeError):
    pass


class Executor:
    def __init__(self, log, sender=send, check=None, grab=vision.capture,
                 poll=None, sleep=time.sleep, clock=time.monotonic):
        self.poll = poll or vision.memory_sensor.poll
        self.sleep, self.clock = sleep, clock
        self.pending_build = None
        self.cal = CAL
        self.log, self.sender, self.check, self.grab = log, sender, check, grab
        self.lock = threading.RLock()
        self.held = set()
        self.generation = 0
        self.dry = True
        self.window = None

    def stop(self):
        with self.lock:
            self.generation += 1
            self.dry = True
            for key in tuple(self.held):
                try:
                    self.sender('up', key, self.window)
                    self.held.discard(key)
                except Exception as exc:
                    self.log(f'释放 {key} 失败 {exc}')

    def emit(self, token, event, value):
        with self.lock:
            if token != self.generation or self.dry or vision.origin(self.window) is None:
                raise RuntimeError('输入已中止，检查前台和分辨率')
            if event == 'down':
                self.held.add(value)
            self.sender(event, value, self.window)
            if event == 'up':
                self.held.discard(value)
        self.sleep(.04)

    def perform(self, token, step):
        def emit(event, value):
            self.emit(token, event, value)

        if step.startswith(('@', '+')):
            if step.startswith('+'):
                emit('down', 'CTRL')
            emit('down', step[1:])
            emit('up', step[1:])
            if step.startswith('+'):
                emit('up', 'CTRL')
        elif step == 'place':
            for xy in self.cal['sites']:
                emit('move', xy)
                r, g, b = self.grab(self.window).getpixel(tuple(xy))[:3]
                if g >= self.cal['green_min'] and g-max(r,b) >= self.cal['green_margin']:
                    emit('down', 'mouse')
                    emit('up', 'mouse')
                    return
            emit('down', 'ESC')
            emit('up', 'ESC')
            raise RuntimeError('无绿色候选位置')
        else:
            names = step.split('/')
            emit('move', self.cal['points'][names[0]])
            emit('down', 'mouse')
            if len(names) == 2:
                emit('move', self.cal['points'][names[1]])
            emit('up', 'mouse')

    def building_ready(self, action):
        if self.pending_build != action:
            return None
        try:
            busy = receipt.snapshot(receipt.read(self.poll, self.window))['build_busy']
            return busy == 0 if busy in (0, 1) else None
        except Exception:
            return None

    def screenshot(self):
        try:
            return self.grab(self.window)
        except Exception:
            return None

    def execute(self, action, token, completed=False):
        if self.check is not None or self.dry:
            return self._steps(action, token, completed)
        if token != self.generation:
            return
        if action == 0:
            return dict(result=True, strength='strong', reason='等待无操作')
        steps = plan(action, completed)
        for attempt in range(2):
            try:
                state = receipt.read(self.poll, self.window)
                before = receipt.preflight(state, action, completed)
            except Exception as exc:
                raise VerificationFailure(f'验证未知，未发送 {exc}') from exc
            frame = self.screenshot() if action == 17 else None
            for step in steps:
                if token != self.generation:
                    return
                self.perform(token, step)

            def check(after):
                if token != self.generation:
                    return receipt.unknown('输入已中止')
                diff = receipt.frame_diff(frame, self.screenshot()) if frame is not None else None
                return receipt.judge(action, before, after, completed, diff)

            result, strength, reason, _ = receipt.wait_verdict(
                self.poll, self.window, check, receipt.timeout(action),
                sleep=self.sleep, clock=self.clock)
            with self.lock:
                if token != self.generation:
                    return
                if result:
                    if 2 <= action <= 8:
                        self.pending_build = None if completed else action
                    self.log(f'动作 {action} 验证成功 {strength} {reason}')
                    return dict(result=result, strength=strength, reason=reason)
                if result is None:
                    raise VerificationFailure('验证未知，未重试 ' + reason)
                if attempt:
                    raise VerificationFailure('验证失败 ' + reason)
                self.log(f'重试动作 {action} {reason}')

    def _steps(self, action, token, completed):
        for step in plan(action, completed):
            if token != self.generation:
                return
            if self.dry:
                self.log('模拟 ' + step)
                continue
            for attempt in range(2):
                self.perform(token, step)
                self.sleep(.12)
                result = self.check(step, self.grab(self.window))
                if result is True:
                    break
                if result is None:
                    raise VerificationFailure('验证未知，未重试 ' + step)
                if attempt:
                    raise VerificationFailure('验证失败 ' + step)
                self.log('重试 ' + step)
