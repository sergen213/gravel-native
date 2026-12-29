"""Check the native weather timeline against the installed, unmodified sequences."""
import ctypes as ct
import math
import unittest
from pathlib import Path

from material_pak import _packages, _read
from sky_sequences import _sequence_text, parse_sequence

Push = ct.c_float * 32
BASIS = [1, 0, 0, 2, 0, 0, 1, -3, 0, 1, 0, 4]
CLOUD = ('cloudiness', 'cloud_base_km', 'cloud_height_km', 'cloud_width_km')


class TimelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = ct.CDLL(Path(__file__).resolve().parent / 'build/timeline-check.so')
        cls.lib.loadWeather.argtypes = [ct.c_char_p, ct.c_size_t]
        cls.lib.loadWeather.restype = ct.c_bool
        cls.lib.readWeather.argtypes = [ct.c_float, ct.c_double, ct.POINTER(ct.c_float)]
        cls.lib.readWeather.restype = ct.c_bool

    def sample(self, time, seconds=0):
        push = Push(*BASIS, *([math.nan] * 20))
        push[15] = 7.5
        self.assertTrue(self.lib.readWeather(time, seconds, push), (time, seconds))
        self.assertEqual(push[:12], BASIS)
        self.assertEqual(push[15], 7.5)
        self.assertTrue(all(map(math.isfinite, push)), (time, seconds, push[:]))
        return push[:]

    def check_values(self, actual, expected):
        for value, target in zip(actual, expected, strict=True):
            self.assertTrue(math.isclose(value, target, rel_tol=1e-6, abs_tol=1e-6), (value, target))

    def check_sky(self, sky):
        # The final key at a repeated timestamp owns the exact sample.
        keys = {float(k['time']): k for k in sky['keyframes']}
        for time, key in keys.items():
            with self.subTest(sky_time=time):
                push = self.sample(time)
                a, e = float(key['SunAzimuth']), float(key['SunElevation'])
                self.check_values(push[12:15], (math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)))
                self.check_values(push[16:19], map(float, sky['Rayleigh'].split(',')))
                self.check_values(push[19:20], [float(key['HazeEccentricity'])])
                self.check_values(push[28:31], map(float, sky['SunIrradiance'].split(',')))

    def check_clouds(self, clouds):
        for key in clouds['keyframes']:
            time = float(key['time'])
            with self.subTest(cloud_time=time):
                push = self.sample(time)
                self.check_values(push[20:24], (float(key[field]) for field in CLOUD))
                self.check_values(push[24:26], (float(key['offsetx']) / 1000, float(key['offsety']) / 1000))
                self.check_values(push[26:28], (float(key['precipitation']), float(key['persistence'])))
                self.check_values(push[31:], [float(key['extinction'])])
                if time > 1:
                    self.assertEqual(push, self.sample(ct.c_float(time).value % 1))
                moving = self.sample(time, 60)
                speed, angle = float(key['wind_speed']), float(key['wind_direction'])
                if speed:
                    self.assertNotEqual(moving[24:26], push[24:26])
                else:
                    self.assertEqual(moving[24:26], push[24:26])
                for i, direction in enumerate((math.sin(angle), math.cos(angle)), 24):
                    self.assertAlmostEqual(moving[i] - push[i], 0.06 * speed * direction, delta=0.0005)

    def check_reload(self, text):
        before = self.sample(0.375)
        # Pass a valid buffer with a short byte count to catch reads past the declared end.
        malformed = text.replace(b'"Haze": "', b'"Haze": "bad', 1)
        for data, size in ((malformed, len(malformed)), (text, len(text.rstrip()) - 1)):
            self.assertFalse(self.lib.loadWeather(data, size))
            self.assertFalse(self.lib.readWeather(0.375, 0, Push()))
            self.assertTrue(self.lib.loadWeather(text, len(text)))
            self.assertEqual(self.sample(0.375), before)

    def test_installed_timelines(self):
        count = 0
        for name, pak, header in _packages():
            if b'/trueskysequence/trueskyasset' not in name.lower():
                continue
            count += 1
            with self.subTest(asset=name.decode('ascii')):
                data = _read(pak, header)
                text = _sequence_text(data).encode('ascii')
                sequence = parse_sequence(data)
                self.assertTrue(self.lib.loadWeather(text, len(text)))
                self.check_sky(sequence['skyKeyframer'])
                self.check_clouds(sequence['cloudKeyframer'])
                self.assertEqual(self.sample(0.375), self.sample(1.375))
                if name.endswith(b'/trueskyassetpoly.uasset'):
                    self.check_reload(text)
                    for section, field, index in (('skyKeyframer', 'HazeEccentricity', 19), ('cloudKeyframer', 'cloudiness', 20)):
                        a, b = sequence[section]['keyframes'][:2]
                        mid = (float(a['time']) + float(b['time'])) / 2
                        self.assertAlmostEqual(self.sample(mid)[index], (float(a[field]) + float(b[field])) / 2, places=5)
        self.assertEqual(count, 67)


if __name__ == '__main__':
    unittest.main()
