import json
import struct
import memory_sensor as sensor
from main import Controller


import unittest
from unittest.mock import patch

import perception


class TestIntelAge(unittest.TestCase):
    @patch("memory_sensor.poll")
    def test_intel_age_reset(self, mock_poll):
        enemy = dict(kind="tanks", own=False, visible=True, x=1, y=1, value=800)
        mock_poll.side_effect = [
            (dict(time_s=1, units=[enemy], buildings=[]), {}),
            (dict(time_s=6, units=[], buildings=[]), {}),
            (dict(time_s=0, units=[], buildings=[]), {}),
        ]

        for time_s, expected in [(1, 0), (6, 5), (0, 120)]:
            with self.subTest(time_s=time_s):
                raw, *_ = perception.observe((1, 2))
                self.assertEqual(raw["intel_age"], expected)


class Snapshot(sensor.Reader):
    base = 0x400000

    def __init__(self, cfg):
        self.sha256 = cfg['sha256']
        self.data = bytearray(0xB00000)

    def read_bytes(self, addr, size):
        return self.data[addr:addr+size]

    def put(self, addr, *values):
        struct.pack_into('<' + 'I'*len(values), self.data, addr, *values)

    def vector(self, addr, items, *objects):
        self.put(addr+4, items)
        self.put(addr+16, len(objects))
        self.put(items, *objects)

    def typename(self, ptr, name):
        self.data[ptr+36:ptr+60] = name.encode().ljust(24, b'\0')
        self.put(ptr+160, 1000)
        self.put(ptr+0x610, 300)


class Calibration(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(sensor.CONFIG.read_text('utf8'))
        m = self.mem = Snapshot(self.cfg)
        m.put(m.base+0x683d4c, 0x10000)
        m.put(m.base+0x47f590, 128, 128)
        m.put(m.base+0x68ed84, 450)
        m.put(m.base+0x47f924, 0x100000)
        m.vector(m.base+0x68eb40, 100, 0x20000, 0x21000, 0x22000)
        m.vector(m.base+0x683de8, 200, 0x23000)
        for i, (name, x, y, own) in enumerate([
                ('GATECH',35,76,True), ('NACNST',72,35,False),
                ('FARM',39,73,False), ('E2',40,73,False)]):
            obj, ptr, cell = 0x20000+i*4096, 0x30000+i*4096, 0x40000+i*4096
            m.put(obj+0x21c, 0x10000 if own else 0x18000)
            m.put(obj+0x9c, x*256, y*256)
            m.put(obj+108, 500)
            m.put(obj+(0x6c0 if i == 3 else 0x520), ptr)
            m.typename(ptr, name)
            m.put(0x100000+4*(x+y*512), cell)
            m.put(cell+0x120, 0xfffe if i == 1 else 0xffff)

    def test_observation(self):
        state, _, errors = sensor.sample(self.mem, self.cfg)
        self.assertFalse(errors)
        self.assertEqual(state['power_drain'], 0)
        self.assertEqual(state['unknown_types'], ['FARM'])
        self.assertEqual([r['kind'] for r in state['buildings']], ['tech','unknown'])
        self.assertEqual(state['units'][0]['health_ratio'], .5)
        raw = perception.summarize(state)
        self.assertEqual(raw['enemy_structures'], 0)
        self.assertEqual(raw['enemy_infantry'], 1)
        self.assertEqual(raw['grid'][12*9+1], 300)
        expected = dict(tech=1, base_health=.5, unit_health=0, danger=.125,
                        intel_age=0, build_busy=0, infantry_busy=0, vehicle_busy=0,
                        exploration=0, time_s=30, faction=-1)
        self.assertEqual({k:raw[k] for k in expected}, expected)
        self.assertTrue(set(expected).isdisjoint(perception.aggregate(raw)[1]))
        self.mem.put(0x43000+0x120, 0xfefe)
        dark = sensor.sample(self.mem, self.cfg)[0]
        self.assertEqual(dark['units'], [])
        self.assertEqual(perception.summarize(dark)['visible_enemy'], 0)
        self.mem.put(self.mem.base+0x47f924, 0)
        self.assertEqual(sensor.sample(self.mem, self.cfg)[0]['unknown_types'], [])

    def test_configured_drain(self):
        # Synthetic fixture address only.
        self.cfg['power_drain'] = [16]
        self.mem.put(0x10000+16, 35)
        self.mem.put(0x10000+0x53a4, 100)
        state, _, errors = sensor.sample(self.mem, self.cfg)
        self.assertFalse(errors)
        self.assertEqual(state['power_drain'], 35)
        self.assertEqual(perception.summarize(state)['power'], 65)

    def test_production(self):
        m = self.mem
        m.vector(m.base+0x683e30, 300, 0x50000)
        m.put(0x50000+108, 0x10000)
        for obj, key in [(0x20000, 'build_busy'), (0x23000, 'infantry_busy')]:
            m.put(0x50000+88, obj)
            busy = sensor.sample(m,self.cfg)[0]['factories']
            self.assertEqual([k for k in busy if busy[k]], [key])
        m.typename(0x34000, 'MTNK')
        m.vector(0x50000+64, 400, 0x30000, 0x34000)
        self.assertEqual(sensor.sample(m,self.cfg)[0]['factories'],
                         dict(build_busy=1, infantry_busy=1, vehicle_busy=1))
        m.put(0x50000+108, 0x18000)
        self.assertFalse(any(sensor.sample(m,self.cfg)[0]['factories'].values()))

    def test_mcv(self):
        raw = perception.summarize(dict(buildings=[], units=[
            dict(own=True,kind='mcv',type_id='SMCV',health_ratio=.4),
            dict(own=True,kind='aa',type_id='HTK',health_ratio=.8)]))
        self.assertEqual((raw['base_health'],raw['unit_health'],raw['faction']),(.4,.8,1))

    def test_warning(self):
        controller = Controller()
        controller.alarm = '急停'
        with patch('memory_sensor.poll',return_value=(sensor.sample(self.mem,self.cfg)[0],{})):
            controller.sample((1,2))
        self.assertEqual(controller.status()['alarm'], '急停')
        self.assertIn('FARM', controller.status()['error'])
