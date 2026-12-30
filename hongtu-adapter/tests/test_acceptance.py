import json
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, Mock

from executor import VerificationFailure
from executor_notebook import Notebook
from main import Controller
from panel import PAGE
from policy import Policy
import perception as v


def frame(state):
    return v.aggregate(v.summarize(state))[0]


class Fog(unittest.TestCase):
    def test_dark_variants(self):
        state = dict(map_width=32, map_height=32, units=[
            dict(kind='miners', own=True, x=1, y=4, value=500)], buildings=[])
        baseline = frame(state)
        self.assertEqual(len(baseline), 226)
        for unit, building in [('aa','base'), ('tanks','factories'), ('air','refineries')]:
            with self.subTest(unit=unit, building=building):
                hidden = dict(own=False, visible=False, value=9999, x=31, y=31)
                sample = dict(state, units=state['units']+[dict(hidden,kind=unit)],
                              buildings=[dict(hidden,kind=building)])
                self.assertEqual(frame(sample), baseline)
                print(unit, building, '226/226 equal')

    def test_memory(self):
        book = Notebook()
        tank = dict(id=4, kind='tanks', own=False, visible=True, x=2, y=5)
        book.update(dict(units=[tank]), 1, 100)
        book.update(dict(units=[dict(tank, visible=False, x=99)]), 1, 101)
        lost, = book.snapshot(130)['lost']
        self.assertEqual((lost['x'],lost['y'],lost['last_seen'],lost['confidence']), (2,5,100,.5))
        self.assertFalse(book.snapshot(160)['lost'])
        book.update(dict(units=[dict(tank,x=7)]), 1, 145)
        self.assertFalse(book.snapshot(145)['lost'])
        self.assertEqual(book.current[0]['x'], 7)

    def test_extras(self):
        state = dict(units=[], buildings=[], map_width=32, map_height=32)
        extra = dict(state, tech=7, superweapon=True, buildings=[
            dict(own=own, visible=True, kind=kind, x=3, y=9, value=8000)
            for kind in ('tech','superweapon') for own in (True,False)])
        book = Notebook()
        with patch('memory_sensor.poll',return_value=(extra,{})):
            raw, vector, _, _ = v.observe(None, book)
        self.assertEqual(vector, frame(dict(state, buildings=extra['buildings'][:2])))
        self.assertEqual(raw['tech'], 1)
        self.assertEqual(len(book.current),4)
        self.assertFalse({'superweapon','x','y'} & raw.keys())
        self.assertEqual(book.snapshot()['source'],'内存只读·非模型输入')

    def test_bad_shapes(self):
        p = Policy()
        for n, m in [(225,30), (227,30), (226,29), (226,31)]:
            with self.assertRaises(ValueError):
                p.step([0]*n, [True]*m)
        with self.assertRaises(ValueError):
            p.step([0]*226, [True]*30, {'history': [[0]*226]*3})

    def test_policy_shapes(self):
        p = Policy()
        p.session = Mock()
        p.session.run.return_value = [Mock()]
        p.session.run.return_value[0].item.return_value = 0
        p.step([0]*226, [True]*30)
        feeds = p.session.run.call_args.args[1]
        self.assertEqual({k:v.shape for k,v in feeds.items()},
                         {'observation':(1,904), 'action_mask':(1,30)})


class Safety(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.c = Controller(Path(tmp.name))

    def start(self):
        self.c.command('confirm', consent=True, **self.c.command('arm', consent=True))

    def test_consent(self):
        self.assertIn('id="start" disabled', PAGE)
        for value in (False, 1, 'true'):
            with self.assertRaises(ValueError):
                self.c.command('arm', consent=value)
        ticket = self.c.command('arm', consent=True)
        with self.assertRaises(ValueError):
            self.c.command('confirm', **ticket)
        self.assertTrue(self.c.executor.dry)

    def test_hash_changed_before_confirm(self):
        c = self.c
        c.window,c.platform = (1,2),True
        with patch('memory_sensor.poll', side_effect=[
                ({},dict(sensor='正常')), ({},dict(sensor='待标定',error='需重新适配',version_mismatch=True))]):
            ticket = c.command('arm', consent=True, live=True)
            with self.assertRaisesRegex(ValueError,'需重新适配'):
                c.command('confirm', consent=True, **ticket)
        self.assertEqual(c.state,'armed')
        self.assertTrue(c.executor.dry)

    @patch('executor.vision.origin', return_value=(0,0))
    def test_interrupt(self, _):
        self.start()
        c = self.c
        e = c.executor
        events, down = [], threading.Event()
        def send(event, key, window):
            events.append((event,key))
            if event == 'down':
                down.set()
        e.poll = Mock(return_value=(dict(units=[dict(own=True, kind='mcv')],
                                         buildings=[]), dict(sensor='正常')))
        e.sender, e.dry = send, False
        def run():
            try:
                c.dispatch(1, [True]*30, 0)
            except RuntimeError as exc:
                events.append(str(exc))
        t = threading.Thread(target=run)
        t.start()
        self.assertTrue(down.wait(1))
        start = time.monotonic()
        c.command('estop')
        elapsed = time.monotonic()-start
        t.join(1)
        self.assertFalse(t.is_alive())
        self.assertLess(elapsed,1)
        self.assertEqual([e[0] for e in events if isinstance(e,tuple)],['move','down','up'])
        self.assertFalse(e.held)
        stop = json.loads(c.archive.active.read_text('utf8').splitlines()[-1])
        self.assertEqual(stop['event'], 'estop')
        self.assertTrue(0 <= stop['stopped'] - stop['requested'] < 1)

    def test_window(self):
        user = Mock()
        user.GetWindowThreadProcessId.side_effect = lambda hwnd, p: setattr(p._obj, 'value', 2)
        def rect(hwnd, p):
            p._obj.right, p._obj.bottom = size
            return True
        user.GetClientRect.side_effect = rect
        c = self.c
        with patch.object(v,'WIN',True), patch.object(v,'user',user,create=True):
            for foreground, size in [(9,v.CAL['size']), (1,[800,600])]:
                self.start()
                c.bound = (1,2)
                c.live = c.focused = True
                user.GetForegroundWindow.return_value = foreground
                c.check_focus()
                self.assertEqual(c.state,'paused')
                self.assertIn('分辨率',c.alarm)

    def test_failures(self):
        self.start()
        c = self.c
        with patch.object(c.executor,'execute',side_effect=VerificationFailure('验证失败')):
            for expected in ('running','running','paused'):
                c.dispatch(1,[True]*30,0)
                self.assertEqual(c.state,expected)

    def test_archive(self):
        self.start()
        c = self.c
        c.dispatch(0,[True]+[False]*29,0)
        c.command('pause')
        self.start()
        c.command('win',timeout=True)
        self.start()
        c.command('loss')
        first, second = map(Path,c.status()['paths'])
        self.assertNotEqual(first,second)
        records = [json.loads(line) for line in first.read_text('utf8').splitlines()]
        self.assertEqual(records[1]['masked'],29)
        self.assertEqual(records[1]['result'],'模拟')
        self.assertTrue(records[-1]['timeout'])
        self.assertEqual(records[-1]['score'],[1,0])
        self.assertIn('duration_s',records[-1])
