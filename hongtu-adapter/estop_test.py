"""纯替身急停测试，不发真实输入。"""
import time
from unittest.mock import patch

from executor import Executor


def check(mode):
    events, logs = [], []
    fail = mode == '失败后重试'

    def sender(event, key, window):
        if fail:
            raise RuntimeError('替身故障')
        if mode == '慢发送':
            time.sleep(.2)
        events.append((event, key))

    e = Executor(logs.append, sender)
    e.dry = False
    keys = {'CTRL', 'mouse', 'A'}
    e.held = keys.copy()
    token = e.generation
    start = time.monotonic()
    with patch('executor.vision.origin', return_value=(0, 0)):
        e.stop()
        ok = e.dry and e.generation == token+1
        if fail:
            ok = ok and e.held == keys and len(logs) == 3
            fail = False
            e.stop()
        try:
            e.emit(token, 'down', 'A')
            ok = False
        except RuntimeError:
            pass
    elapsed = time.monotonic()-start
    return bool(ok and not e.held and elapsed < 1 and len(events) == 3
                and set(events) == {('up', key) for key in keys}), elapsed


def main():
    print(__doc__)
    passed = True
    for mode in ('正常', '慢发送', '失败后重试'):
        ok, elapsed = check(mode)
        print(mode, 'PASS' if ok else 'FAIL', f'{elapsed:.4f}s')
        passed &= ok
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
