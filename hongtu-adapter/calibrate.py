"""Manual offline calibration. Never edits offsets.json."""
import argparse
import ctypes as C
import json
from pathlib import Path
import struct
import time

import memory_sensor as m

S, D, P = C.c_size_t, m.D, m.P


class HeapList(C.Structure):
    _fields_ = [('size', S), ('pid', D), ('heap', S), ('flags', D)]


class Entry(C.Structure):
    _fields_ = [('size', S), ('handle', P), ('addr', S), ('length', S),
                ('flags', D), ('locks', D), ('reserved', D), ('pid', D), ('heap', S)]


def heaps(pid):
    k = C.WinDLL('kernel32', use_last_error=True)
    first = m.bind(k, 'Heap32ListFirst', D, P, P)
    more = m.bind(k, 'Heap32ListNext', D, P, P)
    block = m.bind(k, 'Heap32First', D, P, D, S)
    advance = m.bind(k, 'Heap32Next', D, P)
    close = m.bind(k, 'CloseHandle', D, P)
    snapshot = m.bind(k, 'CreateToolhelp32Snapshot', P, D, D)(1, pid)
    if snapshot == P(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        item = HeapList(C.sizeof(HeapList))
        ok = m.check(first(snapshot, C.byref(item)))
        while ok:
            e = Entry(C.sizeof(Entry))
            valid = block(C.byref(e), pid, item.heap)
            while valid:
                if e.flags != 2 and 0 < e.addr < e.addr + e.length <= 2**32:
                    yield e.addr, e.length
                e.size = C.sizeof(e)
                valid = advance(C.byref(e))
            if C.get_last_error() != 18:  # ERROR_NO_MORE_FILES
                raise C.WinError(C.get_last_error())
            item.size = C.sizeof(item)
            ok = more(snapshot, C.byref(item))
        if C.get_last_error() != 18:
            raise C.WinError(C.get_last_error())
    finally:
        close(snapshot)


def scan(mem, start, size, cash):
    needle = struct.pack('<i', cash)
    end = start + size
    tail = b''
    while start < end:
        n = min(end - start, 4096 - start % 4096)
        try:
            data = tail + mem.read_bytes(start, n)
        except OSError:
            tail = b''
        else:
            pos = data.find(needle)
            while pos >= 0:
                yield start - len(tail) + pos
                pos = data.find(needle, pos + 1)
            tail = data[-3:]
        start += n


def main():
    parser = argparse.ArgumentParser(description='仅单机人工标定，不修改配置')
    parser.add_argument('--cash', type=int)
    parser.add_argument('--pid', type=int)
    args = parser.parse_args()
    path = Path(f'calibration-{time.time_ns()}.txt')
    with path.open('x', encoding='utf8') as report:
        def log(line):
            print(line)
            print(line, file=report)

        log(f'人工标定报告 {path}，不自动写配置')
        games = [p for p, name in m.processes().items() if name == m.EXE]
        log(f'{m.EXE} PID {games}')
        pid = args.pid if args.pid is not None else games[0] if len(games) == 1 else None
        if pid not in games:
            log('请打开单机局，多进程请用 --pid 选择')
            return
        try:
            with m.connect(pid) as mem:
                log(f'PID {pid} base={mem.base:#x} size={mem.size:#x} SHA256={mem.sha256}')
                cfg = json.loads(m.CONFIG.read_text('utf8'))
                _, trials, errors = m.sample(mem, cfg)
                for key, trial in trials.items():
                    log(f'{key} {trial}')
                for error in errors:
                    log(error)
                if args.cash is None:
                    return
                log(f'资金 {args.cash}，仅候选，需人工复核。不可读页跳过。')
                count = 0
                for label, ranges in [('模块', [(mem.base, mem.size)]), ('堆', heaps(pid))]:
                    for addr, size in ranges:
                        for hit in scan(mem, addr, size, args.cash):
                            log(f'{label} {hit:#010x}')
                            count += 1
                            if count >= 10000:
                                log('已截断至一万条，请换用更具区分度的资金值')
                                return
                log(f'候选数 {count}')
        except (OSError, ValueError, AttributeError, struct.error) as exc:
            log(f'采样中止，报告可能不完整。{exc}')


if __name__ == '__main__':
    main()
