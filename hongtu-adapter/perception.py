import ctypes as C
import json
import math
import os
import memory_sensor
from executor_notebook import visible
from ctypes import wintypes as W
from pathlib import Path

from schema import FEATURES, GRID_SCALES

ROOT = Path(__file__).resolve().parent
CAL = json.loads((ROOT / 'calibration.json').read_text(encoding='utf8'))
WIN = os.name == 'nt'
if WIN:
    user = C.WinDLL('user32', use_last_error=True)
    user.SetProcessDPIAware()
    user.GetForegroundWindow.restype = W.HWND
    user.GetClientRect.argtypes = [W.HWND, C.POINTER(W.RECT)]
    user.ClientToScreen.argtypes = [W.HWND, C.POINTER(W.POINT)]
    user.GetWindowThreadProcessId.argtypes = [W.HWND, C.POINTER(W.DWORD)]
    user.GetWindowTextW.argtypes = [W.HWND, W.LPWSTR, C.c_int]
    user.IsWindowVisible.argtypes = [W.HWND]


def locate():
    if not WIN:
        return False, None, '非 Windows'
    names = memory_sensor.processes()
    games = []

    @C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    def visit(hwnd, _):
        pid = W.DWORD()
        user.GetWindowThreadProcessId(hwnd, C.byref(pid))
        if names.get(pid.value) == 'gamemd-spawn.exe' and user.IsWindowVisible(hwnd):
            title = C.create_unicode_buffer(512)
            user.GetWindowTextW(hwnd, title, len(title))
            games.append(((hwnd, pid.value), title.value or 'gamemd-spawn'))
        return True

    user.EnumWindows(visit, 0)
    window, title = next((g for g in games if origin(g[0]) is not None),
                         games[0] if games else (None, '未找到'))
    return 'htesport.client.exe' in names.values(), window, title


def origin(window):
    if not WIN or not window:
        return None
    hwnd, pid = window
    rect, point, current = W.RECT(), W.POINT(), W.DWORD()
    user.GetWindowThreadProcessId(hwnd, C.byref(current))
    if (user.GetForegroundWindow() == hwnd and current.value == pid
            and user.GetClientRect(hwnd, C.byref(rect))
            and [rect.right, rect.bottom] == CAL['size']
            and user.ClientToScreen(hwnd, C.byref(point))):
        return point.x, point.y


def capture(window):
    from PIL import ImageGrab
    pos = origin(window)
    if pos is None:
        raise RuntimeError('游戏未在前台或客户区尺寸不符')
    x, y = pos
    w, h = CAL['size']
    frame = ImageGrab.grab((x, y, x+w, y+h), all_screens=True)
    if origin(window) != pos or frame.size != (w, h) or not frame.convert('L').getbbox():
        raise RuntimeError('截图无效')
    return frame


def aggregate(raw):
    grid = raw.get('grid') or {}
    vector, gaps = [], []
    for i, (name, scale) in enumerate(FEATURES + tuple(
            (f'grid[{j}]', s) for j, s in enumerate(GRID_SCALES))):
        j = i - len(FEATURES)
        value = raw.get(name) if j < 0 else (grid.get(j) if isinstance(grid, dict)
                                             else grid[j] if j < len(grid) else None)
        if type(value) not in (float, int) or not math.isfinite(value):
            gaps.append(name)
            value = 0
        vector.append(max(-1., min(1., value / scale)))
    return vector, gaps


UNIT = ('mcv', 'miners', 'infantry', 'tanks', 'aa', 'air')
BUILDING = ('base', 'power_plants', 'refineries', 'barracks', 'factories',
            'radar', 'tech', 'defenses')


FACTIONS = dict.fromkeys(
    'AMCV E1 GGI ENGINEER ADOG GHOST SPY TANY CLEG SNIPE SEAL MTNK GTNK CMIN FV '
    'MGTK SREF TNKD BFRT ROBOT ORCA BEAG SHAD JUMPJET AEGIS CARRIER DEST DLPH LCRF'.split(), -1)
FACTIONS.update(dict.fromkeys(
    'SMCV YMCV PCV E2 INIT SLAV HARV SMIN HTNK LTNK FLAKT HTK YTNK BRUTE VIRUS '
    'SHK SENGINEER YENGINEER DESO IVAN BORIS DOG APOC DRON V3 ZEP SCHP DISK TELE MIND CAOS'.split(), 1))


def summarize(state, last_seen=None):
    from collections import Counter
    raw = {k: state[k] for k in ('cash', 'power', 'time_s') if k in state}
    width, height = state.get('map_width', 0), state.get('map_height', 0)
    grid, totals, present = {}, [0, 0], False
    for group, kinds in [('units', UNIT), ('buildings', BUILDING)]:
        if group not in state:
            totals = None
            continue
        rows = [r for r in state[group] if visible(r) and r.get('kind') in kinds]
        own = Counter(r['kind'] for r in rows if r['own'])
        enemy = Counter(r['kind'] for r in rows if not r['own'])
        present |= bool(enemy)
        raw.update({k: own[k] for k in kinds})
        if totals is not None:
            if all('value' in r for r in rows):
                for r in rows:
                    totals[int(not r['own'])] += r['value']
            else:
                totals = None
        if group == 'units':
            army = [r for r in rows if r['kind'] in UNIT[2:]]
            combat = [r for r in army if r['own']]
            raw.update(army=len(combat), enemy_infantry=enemy['infantry'],
                       enemy_tanks=enemy['tanks'] + enemy['aa'], enemy_air=enemy['air'])
            if all('value' in r for r in combat):
                raw['own_combat_value'] = sum(r['value'] for r in combat)
            channels = [(0, army), (6, [r for r in rows if r['kind'] == 'miners'])]
        else:
            raw['enemy_structures'] = sum(enemy.values())
            channels = [(4, rows), (8, [r for r in rows if r['kind'] == 'refineries'])]
        if width > 0 and height > 0:
            for channel, objects in channels:
                for side in (0, 1):
                    cells = [0] * 16
                    for r in objects:
                        if int(not r['own']) != side:
                            continue
                        x, y = r.get('x', -1), r.get('y', -1)
                        if not (0 <= x < width and 0 <= y < height) or (
                                channel == 0 and 'value' not in r):
                            break
                        cells[x*4//width + 4*(y*4//height)] += r['value'] if channel == 0 else 1
                    else:
                        grid.update({12*i+channel+side: n for i, n in enumerate(cells)})
    if totals is not None:
        raw['asset_value'], raw['enemy_value'] = totals
    if present or ('units' in state and 'buildings' in state):
        raw['visible_enemy'] = int(present)
    if state.get('power_drain') is not None and 'power' in raw:
        raw['power'] -= state['power_drain']
    if 'frame' in state:
        raw['time_s'] = state['frame'] / 15
    if 'units' in state or 'buildings' in state:
        raw['exploration'] = 0
        raw.update(state.get('factories', {}))
        raw['intel_age'] = (0 if present else 120 if last_seen is None
                            else max(0, raw.get('time_s', last_seen) - last_seen))
        buildings = [r for r in state.get('buildings', []) if r['own'] and r['kind'] in BUILDING]
        units = [r for r in state.get('units', []) if r['own'] and r['kind'] in UNIT]
        mcvs = [r for r in units if r['kind'] == 'mcv']
        def mean_health(rows):
            return sum(r.get('health_ratio', 0) for r in rows) / len(rows) if rows else 0
        raw['base_health'] = mean_health(buildings or mcvs)
        raw['unit_health'] = mean_health([r for r in units if r['kind'] in UNIT[2:]])
        anchors = [r for r in buildings if r['kind'] == 'base'] + mcvs + buildings + units
        anchor = next((r for r in anchors if 'x' in r and 'y' in r), None)
        nearby = sum(1 for r in state.get('units', []) if anchor and visible(r) and not r['own']
                     and r['kind'] in UNIT[2:] and 'x' in r and 'y' in r
                     and math.hypot(r['x']-anchor['x'], r['y']-anchor['y']) <= 14)
        raw['danger'] = min(1, nearby / 8)
        for r in anchors:
            name = r.get('type_id', '')
            if name.startswith(('GA', 'NA', 'YA')):
                raw['faction'] = -1 if name.startswith('GA') else 1
                break
            if name in FACTIONS:
                raw['faction'] = FACTIONS[name]
                break
    if grid:
        raw['grid'] = grid
    return raw


_intel = {}


def observe(window, notebook=None, intel=None):
    if intel is None:
        intel = _intel
    state, status = memory_sensor.poll(window)
    if notebook is not None:
        notebook.update(state, window)
    try:
        now = state['frame']/15 if 'frame' in state else state.get('time_s')
        if intel.get('window') != window or (now is not None and now < intel.get('time', 0)):
            intel.clear()
        intel['window'] = window
        raw = summarize(state, intel.get('last_seen'))
        if now is not None:
            intel['time'] = now
            if raw.get('visible_enemy'):
                intel['last_seen'] = now
        if state.get('unknown_types'):
            status['unknown_types'] = state['unknown_types']
    except ValueError as exc:
        status.update(sensor='待标定', error=str(exc))
        raw = {}
    return raw, *aggregate(raw), status
