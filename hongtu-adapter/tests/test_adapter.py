from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from executor import Executor, PLANS, plan, point
from main import Controller
from perception import CAL, aggregate
from policy import Policy
from schema import Action, ACTION_LABELS


class Tests(unittest.TestCase):
    def test_states(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        c = Controller(Path(tmp.name))
        self.assertEqual(c.state, 'idle')
        with self.assertRaises(ValueError):
            c.command('confirm')
        ticket = c.command('arm', consent=True)
        self.assertEqual(c.state, 'armed')
        c.command('confirm', consent=True, **ticket)
        self.assertTrue(c.executor.dry)
        c.command('pause')
        self.assertEqual(c.state, 'paused')
        c.command('arm', consent=True)
        with self.assertRaises(ValueError):
            c.command('confirm', consent=True, **ticket)
        c.command('estop')
        with self.assertRaises(ValueError):
            c.command('arm', consent=True)
        c.command('reset')
        self.assertEqual(c.state, 'idle')

    @patch('executor.time.sleep')
    @patch('executor.vision.origin', return_value=(0, 0))
    @patch('memory_sensor.poll', return_value=({}, {'sensor':'正常'}))
    def test_stop(self, *_):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        c = Controller(Path(tmp.name))
        events = []
        e = c.executor
        e.sender = lambda *args: events.append(args[:2])
        c.platform, c.window = True, (1, 2)
        ticket = c.command('arm', consent=True, live=True)
        self.assertTrue(e.dry)
        c.command('confirm', consent=True, **ticket)
        token = e.generation
        e.emit(token, 'down', 'CTRL')
        e.emit(token, 'down', 'mouse')
        c.command('estop')
        self.assertCountEqual(events[2:], [('up','CTRL'), ('up','mouse')])
        self.assertFalse(e.held)
        self.assertTrue(e.dry)
        c.command('reset')
        c.command('confirm', consent=True, **c.command('arm', consent=True, live=True))
        with self.assertRaises(RuntimeError):
            e.emit(token, 'down', 'A')
        self.assertEqual(len(events), 4)

    def test_actions(self):
        self.assertEqual((len(PLANS), len(ACTION_LABELS), len(Action)), (30, 30, 30))
        e = Executor(lambda msg: None, self.fail)
        for a in Action:
            self.assertEqual(bool(plan(a)), a != Action.WAIT)
            e.execute(a, 0)
            for step in plan(a):
                if not step.startswith(('@', '+')):
                    for name in step.split('/'):
                        point(CAL['points'][name])
        self.assertEqual(plan(Action.POWER, True)[-1], 'place')
        for site in CAL['sites']:
            point(site)

    def test_features(self):
        v, gaps = aggregate({'cash':15000,'power':-900,'army':0,
                             'grid':{0:3000,191:2}})
        self.assertEqual(len(v), 226)
        self.assertEqual((v[0],v[1],v[34],v[-1]), (.5,-1,.25,1))
        self.assertEqual(len(gaps), 221)
        self.assertNotIn('army', gaps)
        self.assertEqual(aggregate({})[0], [0]*226)

    def test_history(self):
        p = Policy()
        for i in range(3):
            self.assertEqual(p.step([i]*226,[True]*30), 0)
        self.assertEqual([f[0] for f in p.state['history']], [0,0,1,2])
        p.reset()
        self.assertFalse(p.state['history'])

    @patch('executor.time.sleep')
    @patch('executor.vision.origin', return_value=(0,0))
    def test_retry(self, *_):
        events = []
        checks = iter([False, True])
        e = Executor(print, lambda *args: events.append(args), lambda *_: next(checks),
                     lambda _: object())
        e.dry = False
        with patch('executor.plan', return_value=['@A']):
            e.execute(1, 0)
        self.assertEqual(len(events), 4)

    def test_bo5(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        c = Controller(Path(tmp.name))
        for op in ['win','loss','win','loss','win']:
            c.command(op)
        self.assertEqual(c.score, [3,2])
        with self.assertRaises(ValueError):
            c.command('loss')
        c.command('clear')
        self.assertEqual(c.score, [0,0])
