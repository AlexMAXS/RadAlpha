import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import calibrate_sidebar as sidebar
import estop_test
from executor import Executor, VerificationFailure
from main import Controller
import receipt as r
from verify_actions import CALIBRATION, run_items

OK = {'sensor': '正常'}
MCV = dict(own=True, kind='mcv')
BASE = dict(own=True, kind='base')
TANK = dict(own=True, kind='tanks', id=5, x=1, y=1)
START = dict(units=[MCV], buildings=[])
END = dict(units=[], buildings=[BASE])


def queue(busy, cash=100):
    return dict(factories=dict(build_busy=busy), cash=cash)


class Clock:
    now = 0

    def sleep(self, delay):
        self.now += delay

    def __call__(self):
        return self.now


class Receipts(unittest.TestCase):
    def test_produce(self):
        for action in range(2, 13):
            key = r.busy_key(action)
            for x, y, cash, want in [
                    (0, 1, 100, (True, 'strong')), (1, 1, 90, (None, 'unknown')),
                    (0, 0, 90, (None, 'unknown')), (None, None, 90, (True, 'weak')),
                    (0, 0, 110, (False, 'strong'))]:
                a = r.snapshot(dict(cash=100, factories={key: x}))
                b = r.snapshot(dict(cash=cash, factories={key: y}))
                self.assertEqual(r.judge(action, a, b)[:2], want)

    def test_build(self):
        a, b, missing = map(r.snapshot, (START, END, {}))
        self.assertIs(r.judge(1, a, b)[0], True)
        self.assertIs(r.judge(1, a, a)[0], False)
        self.assertIsNone(r.judge(1, b, b)[0])
        self.assertIsNone(r.judge(1, missing, b)[0])
        self.assertTrue(r.judge(2, a, b, True)[0])
        self.assertIsNone(r.judge(2, missing, b, True)[0])
        replaced = r.snapshot(dict(buildings=[dict(BASE, kind='power_plants')]))
        self.assertTrue(r.judge(2, b, replaced, True)[0])
        self.assertIs(r.judge(3, b, replaced, True)[0], False)

    def test_move(self):
        a, b, c = [r.snapshot(dict(units=[unit])) for unit in
                   (TANK, dict(TANK, x=2), dict(TANK, id=6, x=3))]
        self.assertEqual(r.judge(15, a, b)[:2], (True, 'weak'))
        self.assertIs(r.judge(15, a, a)[0], False)
        self.assertIsNone(r.judge(15, a, c)[0])
        self.assertIsNone(r.judge(27, a, b)[0])
        self.assertIsNone(r.judge(13, a, {})[0])

    def test_weak(self):
        a = r.snapshot(START)
        self.assertEqual(r.judge(17, a, a, diff=0)[:2], (True, 'weak'))
        self.assertIsNone(r.judge(17, a, a)[0])
        for key in ('select', 'box_select', 'rally', 'stop'):
            self.assertIsNone(r.judge_primitive(key, {}, {})[0])
            self.assertTrue(r.judge_primitive(key, a, a)[0])

    def test_diff(self):
        self.assertEqual(r.frame_diff(bytes([10, 0]), bytes([0, 20])), 15)
        self.assertEqual(r.frame_diff([[0], [0]], [[2], [4]]), 3)
        self.assertIsNone(r.frame_diff(None, []))
        self.assertIsNone(r.frame_diff([[1, 2]], [[1], [2]]))
        from PIL import Image
        self.assertEqual(r.frame_diff(Image.new('RGB', (100, 60)),
                                      Image.new('RGB', (100, 60), 'white')), 255)

    def test_wait(self):
        for result, elapsed in ((True, .25), (None, .25), (False, 2)):
            clock = Clock()
            verdict = r.wait_verdict(lambda _: ({}, OK), None,
                                     lambda _: (result if clock() else False, 'weak', ''),
                                     2, sleep=clock.sleep, clock=clock)
            self.assertIs(verdict[0], result)
            self.assertEqual(clock(), elapsed)
        self.assertIsNone(r.wait_verdict(Mock(side_effect=OSError), None, None, 2)[0])


class Flow(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.logs = []
        self.poll = Mock()
        self.e = Executor(self.logs.append, Mock(), poll=self.poll,
                          sleep=self.clock.sleep, clock=self.clock)
        self.e.perform = Mock()
        self.e.dry = False
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'cal.json'
        self.path.write_bytes(CALIBRATION.read_bytes())

    def samples(self, *states):
        self.poll.side_effect = [(state, OK) for state in states]

    def test_block(self):
        for state, status in [({}, OK), (START, {}), (dict(units=[]), OK)]:
            self.poll.return_value = state, status
            with self.assertRaisesRegex(VerificationFailure, '未发送'):
                self.e.execute(1, 0)
        self.e.perform.assert_not_called()

    def test_retry(self):
        self.poll.return_value = START, OK
        with self.assertRaisesRegex(VerificationFailure, '验证失败'):
            self.e.execute(1, 0)
        self.assertEqual(self.e.perform.call_count, 4)
        self.assertEqual(self.clock(), 4)

    def test_unknown(self):
        self.samples(START, {})
        with self.assertRaisesRegex(VerificationFailure, '未重试'):
            self.e.execute(1, 0)
        self.assertEqual(self.e.perform.call_count, 2)

    def test_pending(self):
        self.samples(queue(0), queue(1), queue(1), {}, queue(0), START, END)
        self.assertTrue(self.e.execute(2, 0)['result'])
        self.assertIn('strong', self.logs[-1])
        self.e.stop()
        self.assertEqual(self.e.pending_build, 2)
        self.assertIsNone(self.e.building_ready(3))
        self.assertIs(self.e.building_ready(2), False)
        self.assertIsNone(self.e.building_ready(2))
        self.assertTrue(self.e.building_ready(2))
        self.e.dry = False
        self.e.execute(2, 1, True)
        self.assertIsNone(self.e.pending_build)

    def test_dispatch(self):
        c = Controller(self.path.parent)
        c.archive.start()
        c.state, c.live = 'running', True
        c.executor.pending_build = 2
        c.executor.execute = Mock()
        c.executor.building_ready = Mock(side_effect=[False, None, True])
        for _ in range(3):
            c.dispatch(2, [True]*30, 0)
        c.executor.execute.assert_called_once_with(2, 0, True)
        self.assertEqual(c.failures, 0)

    def verify(self, items, **kw):
        return run_items(items, self.e, self.poll, lambda _: bytes([1]), lambda _: True,
                         self.path, live=True, origin=lambda _: (0, 0),
                         sleep=self.clock.sleep, clock=self.clock, **kw)

    def test_whitelist(self):
        self.samples(queue(0), queue(1))
        report = self.verify(['produce'], repeat=3)
        self.assertEqual(report['verified_items_after'], ['produce:power'])
        self.assertEqual(report['ready_after'], [])
        self.samples(START, END)
        report = self.verify(['place'])
        self.assertEqual(report['ready_after'], [2])
        self.assertEqual(report['items']['place']['success_rate'], 1)
        self.poll.side_effect = None
        self.poll.return_value = START, OK
        report = self.verify(['place'])
        self.assertEqual(report['items']['place']['success_rate'], 0)
        self.assertEqual(report['ready_after'], [])
        self.assertEqual(json.loads(self.path.read_text())['verified_items'], ['produce:power'])

    def test_all(self):
        from verify_actions import ITEMS
        a, b = dict(units=[TANK]), dict(units=[dict(TANK, x=4)])
        self.samples(a, a, a, a, a, b, a, a, a, a, queue(0), queue(1), START, END, START, END)
        path = self.path.with_name('report.json')
        report = self.verify(ITEMS, report_path=path)
        self.assertEqual(json.loads(path.read_text()), report)
        self.assertEqual(report['ready_after'], [1, 2, 15])
        self.assertEqual(len(report['verified_items_after']), 8)
        self.assertEqual(json.loads(self.path.read_text())['points_meta']['mcv']['status'], '已验证')

    def test_focus_and_sensor(self):
        report = run_items(['deploy'], self.e, self.poll, Mock(), Mock(), self.path,
                           live=True, origin=lambda _: None)
        self.assertIn('前台', report['error'])
        self.poll.assert_not_called()
        self.poll.return_value = START, dict(sensor='待标定')
        report = self.verify(['deploy'])
        self.assertIn('采样异常', report['error'])
        self.e.perform.assert_not_called()

    def test_dry(self):
        original = self.path.read_bytes()
        run_items(['deploy'], self.e, self.poll, Mock(), Mock(), self.path)
        self.assertEqual(original, self.path.read_bytes())
        self.poll.assert_not_called()
        self.e.perform.assert_not_called()

    def test_manual_and_failure(self):
        cal = json.loads(self.path.read_text())
        cal.update(ready=[1, 29], verified_items=['deploy'])
        self.path.write_text(json.dumps(cal))
        self.poll.return_value = START, OK
        report = self.verify(['deploy'])
        self.assertEqual(report['ready_after'], [29])
        self.assertFalse(report['verified_items_after'])

    def test_stop_after_failure(self):
        self.poll.return_value = dict(units=[TANK]), OK
        report = self.verify(['attack_move', 'deploy'])
        self.assertEqual(report['stopped_after'], 'attack_move')
        self.assertNotIn('deploy', report['items'])
        self.assertEqual(report['ready_after'], [])

    def test_abort(self):
        self.poll.side_effect = KeyboardInterrupt
        report = self.verify(['deploy'])
        self.assertTrue(report['aborted'])
        self.assertTrue(self.e.dry)
        self.e.perform.assert_not_called()


class Tools(unittest.TestCase):
    def test_sidebar(self):
        pixels = [bytearray(1024) for _ in range(768)]
        for row in pixels:
            row[866:] = bytes([90])*158
        for y in (185, 225, 275, 325):
            for x in (880, 946):
                for row in pixels[y:y+(30 if y == 185 else 48)]:
                    row[x:x+60] = bytes([255])*60
        result = sidebar.analyze(pixels, 1024, 768)
        self.assertEqual(result['regions']['sidebar']['value'][0], 866)
        self.assertEqual(result['points']['power']['method'], '边缘检测')
        self.assertEqual(result['points']['factory']['value'], [976, 299])
        cal = dict(points={'power': [1, 2]}, points_meta={'power': dict(status='已验证')})
        sidebar.merge(cal, result)
        self.assertEqual(cal['points']['power'], [1, 2])
        sidebar.merge(cal, result, True)
        self.assertEqual(cal['points']['power'], [910, 249])

    def test_noise(self):
        rng = random.Random(42)
        result = sidebar.analyze([rng.randbytes(1024) for _ in range(768)], 1024, 768)
        for group in ('points', 'regions'):
            self.assertTrue(all(v['method'] == '几何推算' for v in result[group].values()))

    def test_estop(self):
        self.assertEqual(estop_test.main(), 0)
