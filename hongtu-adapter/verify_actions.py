"""单机逐项验证，无需鸿图平台进程。"""
import argparse
import json
import os
import tempfile
import threading
import time
from pathlib import Path

import perception as vision
import receipt
from executor import Executor, plan

CALIBRATION = vision.ROOT / 'calibration.json'
PRODUCTS = dict(zip('power refinery barracks factory radar tech defense miner soldier tank aa'.split(),
                    range(2, 13)))
# 前置项不直接放行，建筑还必须通过 place。
MAPPING = {'deploy': 1, 'attack_move': 15,
           **{'produce:'+name: action for name, action in PRODUCTS.items()}}
ITEMS = {
    'select': ('选中', '改变选择', '侦察单位在标定点', 'scout_unit'),
    'box_select': ('框选', '改变选择', '部队在框内', 'army0/army1'),
    'attack_move': ('A移动', '可能交战', '框内有静止战斗单位，前方可达', 'army0/army1 @A front'),
    'stop': ('停止S', '中断命令', '已选中移动单位', '@S'),
    'rally': ('集结点', '改变出兵方向', '建筑在标定点且可设集结点', 'rally_building home'),
    'produce': ('生产图标点击', '消耗资金', '资金充足、科技满足、队列空闲', 'build power'),
    'place': ('建筑放置空地扫描', '可能误放', '已手动选中完工建筑，显示放置预览', 'place'),
    'deploy': ('展开基地车', '改变基地位置', '无基地，基地车在标定点且可展开', 'mcv @D'),
}


def atomic_write(path, data):
    path = Path(path)
    out = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w', encoding='utf8')
    temp = Path(out.name)
    try:
        with out:
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.write('\n')
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def sequence(item, produce):
    return plan(PRODUCTS[produce]) if item == 'produce' else ITEMS[item][3].split()


def update(cal, key, steps, passed):
    verified = set(cal.get('verified_items', []))
    (verified.add if passed else verified.discard)(key)
    manual = set(cal.get('ready', [])) - set(MAPPING.values())
    if manual:
        print('警告，保留映射外人工编号', sorted(manual))
    ready = {n for name, n in MAPPING.items() if name in verified
             and (not 2 <= n <= 8 or 'place' in verified)}
    cal.update(verified_items=sorted(verified), ready=sorted(ready | manual))
    for step in steps:
        for name in step.split('/'):
            if name in cal.get('points', {}):
                meta = cal.setdefault('points_meta', {}).setdefault(name, {})
                meta['status'] = '已验证' if passed else '待实测'


def attempt(item, steps, product, executor, poll, grab, abort, origin, sleep, clock):
    window, token = executor.window, executor.generation

    def sample(target):
        if abort.is_set() or token != executor.generation:
            raise RuntimeError('急停')
        if origin(target) is None:
            raise RuntimeError('游戏未在前台或客户区不是 1024×768')
        return poll(target)

    def capture():
        try:
            return grab(window)
        except Exception:
            return None

    action = {'attack_move': 15, 'deploy': 1, 'produce': PRODUCTS[product],
              'place': 2}.get(item, 17)
    before = receipt.preflight(receipt.read(sample, window), action, item == 'place')
    frame = capture()
    for step in steps:
        if abort.is_set() or origin(window) is None:
            raise RuntimeError('急停或窗口失焦')
        executor.perform(token, step)

    def judge(after):
        diff = receipt.frame_diff(frame, capture()) if action == 17 else None
        return receipt.judge_primitive(item, before, after, diff, receipt.busy_key(action))

    return receipt.wait_verdict(sample, window, judge, receipt.timeout(action),
                                sleep=sleep, clock=clock)


def run_items(items, executor, poll, grab, confirm_fn, calibration_path, *,
              live=False, produce='power', repeat=1, report_path=None, abort=None,
              origin=None, sleep=time.sleep, clock=time.monotonic, locate=None):
    cal = json.loads(Path(calibration_path).read_text('utf8'))
    abort = abort or threading.Event()
    origin = origin or vision.origin
    report = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), mode='live' if live else 'dry-run',
                  items={}, ready_before=cal.get('ready', []),
                  verified_items_before=cal.get('verified_items', []))
    executor.cal = cal
    executor.grab = grab
    try:
        if live:
            if [1024, 768] != cal.get('size', vision.CAL['size']) or vision.CAL['size'] != [1024, 768]:
                raise ValueError('标定尺寸必须为 1024×768')
            if locate:
                print('启动检查，请在 5 秒内切回游戏前台')
                if abort.wait(5):
                    raise KeyboardInterrupt
                _, executor.window, _ = locate()
            if origin(executor.window) is None:
                raise RuntimeError('游戏未在前台或客户区不是 1024×768')
            if locate:
                receipt.read(poll, executor.window)
            with executor.lock:
                if abort.is_set():
                    raise KeyboardInterrupt
                executor.dry = False
        for item in items:
            if abort.is_set():
                break
            key = 'produce:'+produce if item == 'produce' else item
            steps = sequence(item, produce)
            count = repeat
            if count > 1 and item in ('produce', 'place', 'deploy'):
                print('警告，限制为一次', key)
                count = 1
            name, risk, pre, _ = ITEMS[item]
            print(key, name, risk, '前提', pre, steps, '次数', count)
            attempts = []
            row = report['items'][key] = dict(steps=steps, attempts=attempts,
                                              success_rate=None, passed=None)
            if not live:
                continue
            for i in range(count):
                if abort.is_set() or not confirm_fn(f'{name} {i+1}/{count}，输入 yes 确认 '):
                    break
                start = clock()
                try:
                    result, strength, reason, after = attempt(
                        item, steps, produce, executor, poll, grab, abort, origin, sleep, clock)
                    if after is None:
                        report['error'] = reason
                except (Exception, KeyboardInterrupt) as exc:
                    if isinstance(exc, KeyboardInterrupt):
                        abort.set()
                    executor.stop()
                    report['error'] = str(exc) or '急停'
                    result, strength, reason = receipt.unknown(report['error'])
                attempts.append(dict(result=result, strength=strength, reason=reason,
                                     elapsed_s=clock()-start))
                print(result, strength, reason)
                if abort.is_set() or 'error' in report:
                    break
            if attempts:
                wins = sum(a['result'] is True for a in attempts)
                row.update(success_rate=wins/len(attempts),
                           passed=wins == count and not abort.is_set())
                update(cal, key, steps, row['passed'])
                atomic_write(calibration_path, cal)
            if 'error' in report:
                break
            if attempts and not row['passed']:
                # 坐标或判定已不可信，不再继续更高风险项。
                report['stopped_after'] = key
                print('验证未通过，停止后续项目', key)
                break
    except KeyboardInterrupt:
        abort.set()
    except Exception as exc:
        report['error'] = str(exc)
    finally:
        if live:
            executor.stop()
        report.update(aborted=abort.is_set(), ready_after=cal.get('ready', []),
                      verified_items_after=cal.get('verified_items', []))
        if report_path:
            atomic_write(report_path, report)
    return report


def watch(executor, abort, done):
    while not done.wait(.025):
        if vision.user.GetAsyncKeyState(0x7B) & 0x8000:
            abort.set()
            executor.stop()
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--only', choices=ITEMS)
    parser.add_argument('--yes', action='store_true')
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--produce', choices=PRODUCTS, default='power')
    parser.add_argument('--report', default=time.strftime('verify-report-%Y%m%d-%H%M%S.json'))
    parser.add_argument('--calibration', default=CALIBRATION)
    args = parser.parse_args()
    if args.yes and not args.only:
        parser.error('--yes 只能与 --only 同用')
    if args.repeat < 1:
        parser.error('--repeat 必须为正数')
    e = Executor(print)
    abort, done = threading.Event(), threading.Event()
    if args.live:
        print(__doc__)
        if vision.WIN:
            threading.Thread(target=watch, args=(e, abort, done), daemon=True).start()
        else:
            print('警告，非 Windows，跳过 F12 监听')

    def confirm(prompt):
        if not args.yes:
            answers = []
            def ask():
                try:
                    answers.append(input(prompt).strip() == 'yes')
                except EOFError:
                    answers.append(False)
            threading.Thread(target=ask, daemon=True).start()
            while not answers and not abort.wait(.05):
                pass
            if not answers or not answers[0]:
                return False
        else:
            return not abort.is_set()
        print('请在 5 秒内切回游戏前台')
        return not abort.wait(5)

    try:
        report = run_items([args.only] if args.only else ITEMS, e, e.poll, e.grab, confirm,
                           args.calibration, live=args.live, produce=args.produce,
                           repeat=args.repeat, report_path=args.report, abort=abort,
                           locate=vision.locate)
    finally:
        done.set()
    print('报告', args.report, report.get('error', ''))
    return int(report['aborted'] or 'error' in report or
               any(r['passed'] is False for r in report['items'].values()))


if __name__ == '__main__':
    raise SystemExit(main())
