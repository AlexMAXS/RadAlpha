"""只比较己方状态，缺测与零值分开。"""
import math
import time
from collections import Counter

from perception import UNIT, BUILDING

BUSY = ('build_busy', 'infantry_busy', 'vehicle_busy')
DIFF_MIN = 2


def busy_key(action):
    return BUSY[0 if action <= 8 else 1 if action == 10 else 2]


def snapshot(state):
    state = state or {}
    out = {k: state.get(k) for k in ('cash', 'frame')}
    out.update({k: (state.get('factories') or {}).get(k) for k in BUSY})
    counts = {}
    for group, kinds in (('units', UNIT), ('buildings', BUILDING)):
        rows = state.get(group)
        own = None if rows is None else [r for r in rows if r.get('own')]
        if own is None or any(r.get('own') is None for r in rows):
            own = None
            counts.update(dict.fromkeys(kinds))
        else:
            counts.update(Counter(r.get('kind') for r in own))
            for k in kinds:
                counts.setdefault(k, 0)
        if group == 'units':
            out['positions'] = None if own is None else {
                r['id']: (r['x'], r['y'], r.get('kind')) for r in own
                if all(r.get(k) is not None for k in ('id', 'x', 'y'))}
        else:
            out['own_total_buildings'] = None if own is None else len(own)
    out['counts'] = counts
    return out


def unknown(reason):
    return None, 'unknown', reason


def production(key, a, b):
    x, y = a.get(key), b.get(key)
    c, d = a.get('cash'), b.get('cash')
    msg = f'{key} {x}→{y}，资金 {c}→{d}'
    if x == 1:
        return unknown('队列已忙，无法归因 ' + msg)
    if (x, y) == (0, 1):
        return True, 'strong', '开始生产 ' + msg
    if None in (c, d):
        return unknown(msg)
    if None in (x, y) and d < c:
        return True, 'weak', '仅资金减少 ' + msg
    if (x, y) == (0, 0) and d >= c:
        return False, 'strong', '未开始生产 ' + msg
    return unknown('无法归因 ' + msg)


def placement(a, b, kind=None):
    x, y = (s.get('own_total_buildings') for s in (a, b))
    if None in (x, y):
        return unknown('缺少建筑列表')
    if kind:
        p, q = (s.get('counts', {}).get(kind) for s in (a, b))
        if None not in (p, q) and q > p:
            return True, 'strong', f'己方 {kind} {p}→{q}'
    return y > x, 'strong', f'己方建筑 {x}→{y}'


def relevant(action, kind):
    return action in (13, 29) or (kind == 'miners' if action == 27 else kind in UNIT[2:])


def movement(action, a, b):
    matched = 0
    for uid, (x, y, kind) in (a.get('positions') or {}).items():
        end = (b.get('positions') or {}).get(uid)
        if not end or not relevant(action, kind) or not relevant(action, end[2]):
            continue
        matched += 1
        if math.dist((x, y), end[:2]) >= 1:
            return True, 'weak', f'单位 {uid} {(x,y)}→{end[:2]}，可能本就在移动'
    if matched:
        return False, 'weak', f'{matched} 个单位位移不足 1 格'
    return unknown('无可对照的己方单位坐标')


def weak(a, b, diff, repair=False):
    if repair and diff is None:
        return unknown('维修缺少截图')
    keys = ('cash', *BUSY, 'positions', 'own_total_buildings')
    valid = any(a.get(k) is not None and b.get(k) is not None for k in keys + ('frame',))
    stable = valid and all(a.get(k) == b.get(k) for k in keys)
    if (diff is not None and diff >= DIFF_MIN) or (valid if repair else stable):
        return True, 'weak', f'弱验证，画面差 {diff}，未检测到异常'
    return unknown(f'弱验证证据不足，画面差 {diff}')


def judge(action, before, after, completed=False, diff=None):
    a, b = before or {}, after or {}
    if action == 0:
        return True, 'strong', '等待无操作'
    if action == 1:
        m, n = (s.get('counts', {}).get('mcv') for s in (a, b))
        x, y = (s.get('counts', {}).get('base') for s in (a, b))
        msg = f'基地车 {m}→{n}，基地 {x}→{y}'
        if m and x == 0 and y is not None and (y or n):
            return y >= 1, 'strong', msg
        return unknown(msg)
    if 2 <= action <= 8 and completed:
        return placement(a, b, BUILDING[action-1])
    if 2 <= action <= 12:
        return production(busy_key(action), a, b)
    if action == 17:
        return weak(a, b, diff, True)
    return movement(action, a, b)


def judge_primitive(kind, before, after, diff=None, busy_key=None):
    a, b = before or {}, after or {}
    if kind in ('select', 'box_select', 'stop', 'rally'):
        return weak(a, b, diff)
    if kind == 'produce' and busy_key in BUSY:
        return production(busy_key, a, b)
    if kind == 'place':
        return placement(a, b)
    if kind in ('deploy', 'attack_move'):
        return judge(1 if kind == 'deploy' else 15, a, b)
    return unknown('缺少动作或队列信息')


def frame_diff(a, b):
    if a is None or b is None:
        return None
    if hasattr(a, 'convert'):
        if getattr(b, 'size', None) != a.size:
            return None
        a, b = (im.convert('L').resize((64, 48)).tobytes() for im in (a, b))
    if isinstance(a, bytes) or isinstance(b, bytes):
        if not isinstance(a, bytes) or not isinstance(b, bytes):
            return None
        a, b = [a], [b]
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)):
        return None
    if not a or len(a) != len(b):
        return None
    w = len(a[0])
    if not w or any(len(row) != w for rows in (a, b) for row in rows):
        return None
    return sum(abs(x-y) for r, s in zip(a, b) for x, y in zip(r, s))/(w*len(a))


def required_fields(action, completed=False):
    if action == 1:
        return {'units', 'buildings'}
    if 2 <= action <= 8 and completed:
        return {'buildings'}
    if 2 <= action <= 12:
        return {'factories'}
    return set() if action in (0, 17) else {'units'}


def read(poll, window):
    state, status = poll(window)
    if status.get('sensor') != '正常':
        raise ValueError(status.get('error') or '内存采样异常')
    return state


def preflight(state, action, completed=False):
    fields = required_fields(action, completed)
    missing = [k for k in fields if state.get(k) is None]
    if missing:
        raise ValueError('缺少 ' + ','.join(missing))
    before = snapshot(state)
    if 'factories' in fields:
        if before[busy_key(action)] != 0:
            raise ValueError('队列已忙或未知')
    elif fields and judge(action, before, before, completed)[0] is None:
        raise ValueError('缺少可验证的初始状态')
    return before


def timeout(action):
    return .5 if action == 17 else 3 if action >= 13 else 2


def wait_verdict(poll, window, judge_fn, timeout, interval=.25,
                 sleep=time.sleep, clock=time.monotonic):
    deadline = clock() + timeout
    while True:
        try:
            after = snapshot(read(poll, window))
        except Exception as exc:
            return *unknown(f'采样异常 {exc}'), None
        verdict = judge_fn(after)
        remaining = deadline - clock()
        if verdict[0] is not False or remaining <= 0:
            return *verdict, after
        sleep(min(interval, remaining))
