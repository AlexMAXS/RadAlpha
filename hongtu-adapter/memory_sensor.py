"""P1, 32-bit target. Every process handle is scoped to one sample."""
import csv
import ctypes as C
from ctypes import wintypes as W
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
from contextlib import contextmanager

EXE = 'gamemd-spawn.exe'
CONFIG = Path(__file__).with_name('offsets.json')
PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
ACCESS = PROCESS_VM_READ | PROCESS_QUERY_LIMITED_INFORMATION
FALLBACK_ACCESS = PROCESS_VM_READ | PROCESS_QUERY_INFORMATION
TOKEN_ADJUST_PRIVILEGES = 0x20
SE_PRIVILEGE_ENABLED = 2
ERROR_NOT_ALL_ASSIGNED = 1300
P = C.c_void_p
D = W.DWORD


def processes():
    if os.name != 'nt':
        return {}
    rows = subprocess.check_output(['tasklist', '/FO', 'CSV', '/NH'],
                                   creationflags=subprocess.CREATE_NO_WINDOW,
                                   timeout=4).decode('mbcs', 'replace')
    return {int(r[1]): r[0].lower() for r in csv.reader(rows.splitlines())
            if len(r) >= 2 and r[1].isdigit()}


class Module(C.Structure):
    _fields_ = [('base', P), ('size', D), ('entry', P)]


def bind(lib, name, result, *args):
    f = getattr(lib, name)
    f.argtypes, f.restype = args, result
    return f


def check(ok):
    if not ok:
        raise C.WinError(C.get_last_error())
    return ok


class Reader:
    def read_bytes(self, addr, size):
        if not 0 < addr < addr + size <= 1 << 32:
            raise ValueError('地址超出32位范围')
        buf = C.create_string_buffer(size)
        got = C.c_size_t()
        check(self.read(self.handle, addr, buf, size, C.byref(got)))
        if got.value != size:
            raise OSError('读取不完整')
        return buf.raw

    def read_u32(self, addr):
        return struct.unpack('<I', self.read_bytes(addr, 4))[0]

    read_ptr = read_u32

    def read_i32(self, addr):
        return struct.unpack('<i', self.read_bytes(addr, 4))[0]

    def read_f32(self, addr):
        return struct.unpack('<f', self.read_bytes(addr, 4))[0]


class LUID(C.Structure):
    _fields_ = [('low', D), ('high', W.LONG)]


class TokenPrivileges(C.Structure):
    # TOKEN_PRIVILEGES with one LUID_AND_ATTRIBUTES entry.
    _fields_ = [('count', D), ('luid', LUID), ('attributes', D)]


def enable_debug_privilege():
    try:
        kernel = C.WinDLL('kernel32', use_last_error=True)
        adv = C.WinDLL('advapi32', use_last_error=True)
        close = bind(kernel, 'CloseHandle', W.BOOL, P)
        process = bind(kernel, 'GetCurrentProcess', P)()
        token = P()
        check(bind(adv, 'OpenProcessToken', W.BOOL, P, D, P)(
            process, TOKEN_ADJUST_PRIVILEGES, C.byref(token)))
        try:
            privileges = TokenPrivileges(1, LUID(), SE_PRIVILEGE_ENABLED)
            check(bind(adv, 'LookupPrivilegeValueW', W.BOOL, W.LPCWSTR, W.LPCWSTR, P)(
                None, 'SeDebugPrivilege', C.byref(privileges.luid)))
            adjust = bind(adv, 'AdjustTokenPrivileges', W.BOOL, P, W.BOOL, P, D, P, P)
            C.set_last_error(0)
            check(adjust(token, False, C.byref(privileges), 0, None, None))
            error = C.get_last_error()
            if error == ERROR_NOT_ALL_ASSIGNED:
                return 'SeDebugPrivilege 未启用（令牌未分配，1300）'
            if error:
                raise C.WinError(error)
            return 'SeDebugPrivilege 已启用'
        finally:
            close(token)
    except (OSError, AttributeError) as exc:
        return f'SeDebugPrivilege 未启用（{exc}）'


def _load_module(ps, mem):
    h = mem.handle
    enum = bind(ps, 'EnumProcessModulesEx', W.BOOL, P, P, D, P, D)
    needed = D()
    modules = (P * 256)()
    while True:
        check(enum(h, modules, C.sizeof(modules), C.byref(needed), 3))
        if needed.value <= C.sizeof(modules):
            break
        modules = (P * (needed.value // C.sizeof(P)))()
    check(needed.value and modules[0])
    info = Module()
    check(bind(ps, 'GetModuleInformation', W.BOOL, P, P, P, D)(
        h, modules[0], C.byref(info), C.sizeof(info)))
    path = C.create_unicode_buffer(32768)
    check(bind(ps, 'GetModuleFileNameExW', D, P, P, W.LPWSTR, D)(
        h, modules[0], path, len(path)))
    exe = Path(path.value)
    if exe.name.lower() != EXE:
        raise ValueError('目标进程不符')
    with exe.open('rb') as f:
        mem.sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
        f.seek(0x3c)
        f.seek(int.from_bytes(f.read(4), 'little'))
        if f.read(6) != b'PE\0\0L\x01':
            raise ValueError('仅支持 x86 游戏')
    mem.base, mem.size = info.base, info.size


@contextmanager
def connect(pid, status=None):
    privilege = enable_debug_privilege()
    if status is not None:
        status['privilege'] = privilege
    k = C.WinDLL('kernel32', use_last_error=True)
    ps = C.WinDLL('psapi', use_last_error=True)
    close = bind(k, 'CloseHandle', W.BOOL, P)
    mem = Reader()
    mem.read = bind(k, 'ReadProcessMemory', W.BOOL, P, P, P, C.c_size_t, P)
    open_process = bind(k, 'OpenProcess', P, D, W.BOOL, D)
    for access in (ACCESS, FALLBACK_ACCESS):
        mem.handle = open_process(access, False, pid)
        try:
            try:
                check(mem.handle)
                _load_module(ps, mem)
            except OSError as exc:
                denied = getattr(exc, 'winerror', None) == 5
                if access == ACCESS and (not mem.handle or denied):
                    continue
                if denied:
                    raise C.WinError(5, '访问被拒绝。游戏以管理员身份运行时，面板需以管理员身份重启。'
                                     '请右键选择“以管理员身份运行”，或在管理员终端运行 python main.py。') from exc
                raise
            yield mem
            return
        finally:
            if mem.handle:
                close(mem.handle)


def resolve(mem, base, offsets):
    if not base or not isinstance(offsets, list) or not offsets:
        raise ValueError('缺少基址或指针链')
    for i, off in enumerate(offsets):
        if type(off) is not int or not 0 < base + off < 2**32:
            raise ValueError('无效偏移')
        address = base + off
        if i == len(offsets) - 1:
            return address
        base = mem.read_ptr(address)
        if not base:
            raise ValueError('空指针')


class VersionMismatch(ValueError):
    pass


def verify(mem, cfg):
    expected = cfg.get('sha256')
    if not expected:
        raise ValueError('待标定 SHA256')
    if mem.sha256 != str(expected).lower():
        raise VersionMismatch('exe 版本不符，需重新适配')


def entities(mem, head, player, node, types):
    if not player or not types or any(type(node.get(k)) is not int for k in
                                      ('owner', 'visible', 'next', 'kind')):
        raise ValueError('缺少玩家或节点配置')
    seen = set()
    while head:
        if head in seen or len(seen) >= 16384:
            raise ValueError('链表异常')
        seen.add(head)
        owner = mem.read_ptr(head + node['owner'])
        own = owner == player
        if owner and (own or mem.read_bytes(head + node['visible'], 1) == b'\x01'):
            kind = types[str(mem.read_u32(head + node['kind']))]
            row = dict(id=head, own=own, visible=True, kind=kind)
            for key in ('x', 'y', 'value'):
                if type(node.get(key)) is int:
                    row[key] = mem.read_i32(head + node[key])
            yield row
        head = mem.read_ptr(head + node['next'])


def vector_ptrs(mem, addr):
    items = mem.read_ptr(addr + 4)
    count = mem.read_i32(addr + 16)
    if not 0 <= count <= 8192 or (count and not items):
        raise ValueError('向量异常')
    for i in range(count):
        ptr = mem.read_ptr(items + 4*i)
        if ptr:
            yield ptr


def cell_visible(mem, cells, x, y):
    if not cells or not (0 <= x < cells['stride'] and 0 <= y < cells['stride']):
        return False
    try:
        items = mem.read_ptr(mem.base + cells['instance'] + cells['items'])
        if not items:
            return False
        cell = mem.read_ptr(items + 4*(x + y*cells['stride']))
        return bool(cell) and mem.read_bytes(cell + cells['shroud'], 1) == b'\xff'
    except (OSError, ValueError, struct.error):
        return False


def type_name(mem, ptr, node):
    return mem.read_bytes(ptr + node.get('type_id', 36), 24).split(b'\0')[0].decode('ascii', 'replace')


def vector_entities(mem, offset, type_offset, player, node, types, cells=None):
    rows = []
    for head in vector_ptrs(mem, mem.base + offset):
        own = mem.read_ptr(head + node['owner']) == player
        x = mem.read_i32(head + node['x']) // 256
        y = mem.read_i32(head + node['y']) // 256
        if not own and not cell_visible(mem, cells, x, y):
            continue
        ptr = mem.read_ptr(head + type_offset)
        if not ptr:
            continue
        name = type_name(mem, ptr, node)
        health = mem.read_i32(head + node['health'])
        maximum = mem.read_i32(ptr + node.get('max_health', 0xa0))
        rows.append(dict(id=head, own=own, visible=True, kind=types.get(name, 'unknown'),
                         type_id=name, x=x, y=y, health=health,
                         health_ratio=max(0, min(1, health/maximum)) if maximum > 0 else 0,
                         value=mem.read_i32(ptr + node.get('cost', 0x610))))
    return rows


def production(mem, cfg, player, unknown):
    f, node, types = cfg['factories'], cfg['node'], cfg['types']
    busy = dict(build_busy=0, infantry_busy=0, vehicle_busy=0)

    def mark(name):
        kind = types.get(name)
        if not kind:
            unknown.add(name)
        elif kind == 'infantry' or name in ('FLAKT', 'JUMPJET', 'LUNR'):
            busy['infantry_busy'] = 1
        elif kind in ('tanks', 'miners', 'aa', 'air', 'mcv'):
            busy['vehicle_busy'] = 1
        else:
            busy['build_busy'] = 1

    for factory in vector_ptrs(mem, mem.base + f['offset']):
        if mem.read_ptr(factory + f['owner']) != player:
            continue
        obj = mem.read_ptr(factory + f['object'])
        if obj:
            candidate = None
            for group in ('buildings', 'infantry', 'vehicles'):
                try:
                    ptr = mem.read_ptr(obj + cfg['vectors'][group]['type_offset'])
                    if not ptr:
                        continue
                    name = type_name(mem, ptr, node)
                except (ValueError, OSError, struct.error):
                    continue
                if name in types:
                    candidate = name
                    break
                if not candidate and re.fullmatch('[A-Z][A-Z0-9_]*', name):
                    candidate = name
            if candidate:
                mark(candidate)
        for ptr in vector_ptrs(mem, factory + f['queue']):
            mark(type_name(mem, ptr, node))
    return busy


def sample(mem, cfg):
    verify(mem, cfg)
    state, trials, errors = {}, {}, []
    player = None
    for key in ('local_player', 'cash', 'power', 'power_drain', 'map_width', 'map_height',
                'frame', 'time_s', 'units', 'buildings'):
        if key == 'power_drain' and not cfg.get(key):
            continue
        if key == 'time_s' and 'frame' in state:
            state[key] = state['frame'] / 15
            continue
        try:
            base = player if key in ('cash', 'power', 'power_drain') else mem.base
            addr = resolve(mem, base, cfg.get(key))
            pointer = key in ('local_player', 'units', 'buildings')
            value = mem.read_ptr(addr) if pointer else mem.read_i32(addr)
            trials[key] = f'{addr:#x} -> {hex(value) if pointer else value}'
            if key == 'local_player':
                if not value:
                    raise ValueError('玩家为空')
                player = value
            elif pointer:
                state[key] = list(entities(mem, value, player, cfg['node'], cfg['types']))
            else:
                if key.startswith('map_') and value <= 0:
                    raise ValueError('地图尺寸无效')
                state[key] = value
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f'{key}: {exc}')
    node = cfg.get('node')
    vectors = cfg.get('vectors')
    if isinstance(vectors, dict) and player and isinstance(node, dict):
        try:
            state['buildings'] = vector_entities(
                mem, vectors['buildings']['offset'], vectors['buildings']['type_offset'],
                player, node, cfg.get('types') or {}, cfg.get('cells'))
            state['units'] = []
            for key in ('infantry', 'vehicles'):
                state['units'] += vector_entities(
                    mem, vectors[key]['offset'], vectors[key]['type_offset'],
                    player, node, cfg.get('types') or {}, cfg.get('cells'))
            errors = [e for e in errors if not e.startswith(('units:', 'buildings:'))]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            errors.append(f'vectors: {exc}')
        unknown = {r['type_id'] for k in ('units', 'buildings') for r in state.get(k, [])
                   if r['kind'] == 'unknown'}
        if cfg.get('factories'):
            try:
                state['factories'] = production(mem, cfg, player, unknown)
            except (OSError, ValueError, KeyError, struct.error) as exc:
                errors.append(f'factories: {exc}')
        state['unknown_types'] = sorted(unknown)
        state.setdefault('power_drain', None)
    else:
        for field in ('x', 'y', 'value'):
            if not isinstance(node, dict) or type(node.get(field)) is not int:
                errors.append(f'node.{field} 待标定')
    return state, trials, errors


def poll(window):
    status = dict(sensor='未连接', base='—', digest='—', error='', privilege='SeDebugPrivilege 未尝试')
    if window and os.name == 'nt':
        try:
            with connect(window[1], status) as mem:
                status.update(base=hex(mem.base), digest=mem.sha256[:12], sensor='待标定')
                state, _, errors = sample(mem, json.loads(CONFIG.read_text('utf8')))
                status.update(sensor='待标定' if errors else '正常', error=' / '.join(errors))
                return state, status
        except (OSError, ValueError, AttributeError) as exc:
            status['version_mismatch'] = isinstance(exc, VersionMismatch)
            status['error'] = str(exc)
    return {}, status
