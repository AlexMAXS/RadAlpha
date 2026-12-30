import inspect
from contextlib import nullcontext
from main import Controller
import struct
import unittest
from unittest.mock import patch, call, Mock

import calibrate
import memory_sensor as m
import perception as v


class Fake(m.Reader):
    base = 100
    sha256 = 'a' * 64

    def __init__(self):
        self.data = bytearray(8192)

    def read_bytes(self, addr, size):
        return self.data[addr:addr+size]


class MemoryTests(unittest.TestCase):
    def test_chain(self):
        mem = Fake()
        struct.pack_into('<I', mem.data, 104, 200)
        struct.pack_into('<I', mem.data, 208, 300)
        struct.pack_into('<if', mem.data, 312, -8, 1.25)
        addr = m.resolve(mem, mem.base, [4, 8, 12])
        self.assertEqual(addr, 312)
        self.assertEqual(mem.read_i32(addr), -8)
        self.assertEqual(mem.read_f32(addr+4), 1.25)
        with self.assertRaises(ValueError):
            m.resolve(mem, 100, [0, 4])

    def test_fog(self):
        own = dict(own=True, kind='infantry', x=1, y=3, value=100)
        tank = dict(own=False, kind='tanks', x=15, y=15, value=1200, visible=True)
        building = dict(tank, kind='refineries')
        state = dict(cash=15000, power=-100, map_width=16, map_height=16,
                     units=[own, tank], buildings=[building])
        raw = v.summarize(state)
        for flag in (False, None, 2, 'true'):
            state['units'].append(dict(tank, visible=flag))
            state['buildings'].append(dict(building, visible=flag))
        self.assertEqual(raw, v.summarize(state))
        self.assertEqual((raw['enemy_tanks'], raw['enemy_structures'], raw['enemy_value']),
                         (1, 1, 2400))
        vector, gaps = v.aggregate(raw)
        self.assertEqual(len(vector), 226)
        self.assertEqual(vector[:2], [.5, -.2])
        self.assertEqual(vector[34+180+1], .1)
        self.assertEqual(vector[34+180+9], 1/3)
        self.assertIn('grid[2]', gaps)
        state.update(units=[dict(tank, visible=False)], buildings=[])
        self.assertEqual(v.summarize(state)['visible_enemy'], 0)

    def test_sample(self):
        mem = Fake()
        cfg = dict(sha256=mem.sha256, local_player=[0], cash=[4], units=[4],
                   node=dict(owner=0, next=4, visible=8, kind=12), types={'1':'tanks'})
        struct.pack_into('<II', mem.data, 100, 200, 300)
        struct.pack_into('<i', mem.data, 204, 9876)
        struct.pack_into('<IIII', mem.data, 300, 500, 0, 0, 999)
        state, _, errors = m.sample(mem, cfg)
        self.assertEqual(state, dict(cash=9876, units=[]))
        self.assertTrue(errors)
        mem.data[308] = 1
        mem.data[312:316] = struct.pack('<I', 1)
        self.assertEqual(m.sample(mem, cfg)[0]['units'][0]['kind'], 'tanks')

    def test_version(self):
        mem = Fake()
        with patch.object(mem, 'read_bytes', side_effect=AssertionError):
            for cfg in ({}, {'sha256':'b'*64}):
                with self.assertRaises(ValueError):
                    m.sample(mem, cfg)
        with patch('memory_sensor.poll', return_value=({}, {'sensor':'待标定'})):
            _, vector, gaps, _ = v.observe(None)
            self.assertEqual(vector, [0]*226)
            self.assertEqual(len(gaps), 226)

    def test_panel_mismatch(self):
        controller = Controller()
        with patch.object(m, 'os') as system, patch.object(m, 'connect', return_value=nullcontext(Fake())), \
                patch.object(m, 'CONFIG') as config, patch.object(v, 'capture', side_effect=AssertionError):
            system.name = 'nt'
            config.read_text.return_value = '{"sha256":"wrong"}'
            vector, _ = controller.sample((1, 2))
        status = controller.status()
        self.assertEqual((status['sensor'], status['base'], status['digest']),
                         ('待标定', '0x64', 'a'*12))
        self.assertIn('版本不符', status['error'])
        self.assertTrue(status["version_mismatch"])
        self.assertIn("需重新适配", status["error"])
        self.assertEqual(vector, [0]*226)
        self.assertEqual(len(status['gaps']), 226)

    def test_scan(self):
        mem = Fake()
        for addr in (100, 4095, 6000):
            struct.pack_into('<i', mem.data, addr, 12345)
        self.assertEqual(list(calibrate.scan(mem, 3000, 2000, 12345)), [4095])

    def test_read_only(self):
        self.assertEqual((m.PROCESS_VM_READ, m.PROCESS_QUERY_INFORMATION, m.ACCESS),
                         (16, 1024, 0x1010))
        self.assertEqual(m.FALLBACK_ACCESS, 0x0410)
        for module in (m, calibrate):
            source = inspect.getsource(module)
            for api in ('Write'+'ProcessMemory', 'Virtual'+'AllocEx', 'Create'+'RemoteThread'):
                self.assertNotIn(api, source)


class WindowsTests(unittest.TestCase):
    def setUp(self):
        def win_error(code, message='失败'):
            error = OSError(f'[WinError {code}] {message}')
            error.winerror = code
            return error

        self.api = Mock()
        self.last_error = Mock(return_value=5)
        for name, func in [('WinDLL', Mock(return_value=self.api)),
                           ('get_last_error', self.last_error),
                           ('set_last_error', Mock()), ('WinError', win_error)]:
            replacement = patch.object(m.C, name, func, create=True)
            replacement.start()
            self.addCleanup(replacement.stop)

    def test_privilege(self):
        for code, expected in [(0, '已启用'), (1300, '未分配')]:
            self.last_error.return_value = code
            self.assertIn(expected, m.enable_debug_privilege())
        self.assertEqual(self.api.AdjustTokenPrivileges.call_count, 2)
        self.api.LookupPrivilegeValueW.return_value = False
        self.assertIn('未启用', m.enable_debug_privilege())
        self.assertEqual(self.api.CloseHandle.call_count, 3)

    @patch.object(m, '_load_module')
    def test_fallback(self, load):
        self.api.OpenProcess.side_effect = [None, 42]
        self.api.OpenProcessToken.return_value = False
        with m.connect(7) as mem:
            self.assertEqual(mem.handle, 42)
        self.assertEqual(self.api.OpenProcess.call_args_list,
                         [call(0x1010, False, 7), call(0x410, False, 7)])
        self.api.CloseHandle.assert_called_once_with(42)

    @patch.object(m, '_load_module')
    def test_module_denied(self, load):
        self.api.OpenProcessToken.return_value = False
        self.api.OpenProcess.side_effect = [41, 42]
        load.side_effect = [m.C.WinError(5), None]
        with m.connect(7) as mem:
            self.assertEqual(mem.handle, 42)
            self.api.CloseHandle.assert_called_once_with(41)
        self.assertEqual(self.api.CloseHandle.call_args_list, [call(41), call(42)])

    @patch.object(m, 'os')
    def test_denied_status(self, system):
        system.name = 'nt'
        self.last_error.side_effect = [1300, 5, 5]
        self.api.OpenProcess.return_value = None
        state, status = m.poll((1, 7))
        self.assertEqual(state, {})
        self.assertIn('1300', status['privilege'])
        for text in ('WinError 5', '以管理员身份重启', '右键', '管理员终端', 'main.py'):
            self.assertIn(text, status['error'])
