"""Private offline trueSKY checks against the installed game."""
import unittest

from library import BASE
from shaders import read_pak
from sky_effects import EFFECTS, convert_effect
from sky_passes import parse_effect
from sky_sequences import load_sequence, parse_sequence, sequences


class SkyTests(unittest.TestCase):
    POLY = 'gravel/Content/Maps/tracks/LR_Polynesia/TrueSkySequence/trueskyassetpoly'

    def test_polynesia_authored_weather(self):
        clear = load_sequence(BASE, self.POLY + '.uasset')
        cloudy = load_sequence(BASE, self.POLY + '_Cloudy.uasset')
        rain = load_sequence(BASE, self.POLY + '_Rainy.uasset')
        self.assertEqual([len(s['skyKeyframer']['keyframes']) for s in (clear, cloudy, rain)], [5, 4, 1])
        self.assertEqual(len(clear['cloud2DKeyframer']['keyframes']), 2)
        self.assertEqual(float(rain['cloudKeyframer']['keyframes'][0]['precipitation']), 0)
        self.assertGreater(len({float(key['time']) for key in clear['skyKeyframer']['keyframes']}), 1)
        with self.assertRaises(ValueError):
            parse_sequence(read_pak(BASE, self.POLY + '.uasset')[:512])

    def test_weather_keys_retain_duplicates_and_out_of_range_times(self):
        track = 'gravel/Content/Maps/tracks/LR_Australia/TrueSkySequence/trueskyassetAustralia'
        layouts = {name: seq for name, seq in sequences() if name.startswith(track)}
        cloudy = layouts[track + '_Cloudy.uasset']
        keys = cloudy['skyKeyframer']['keyframes'][:6]
        self.assertEqual([float(k['time']) for k in keys], [0] * 6)
        self.assertEqual([float(k['Haze']) for k in keys], [50, 0, 0, 0, 50, 0])
        layout = layouts[track + '_layout4.uasset']
        key = layout['cloudKeyframer']['keyframes'][10]
        self.assertAlmostEqual(float(key['time']), 1.07635176)
        self.assertAlmostEqual(float(key['precipitation']), 0.289)

    def test_nested_cloud_masks_remain_key_specific(self):
        sequence = next(s for name, s in sequences() if name.endswith('/trueskyasset_Montebianco_Cloud_v01.uasset'))
        keys = sequence['cloudKeyframer']['keyframes']
        self.assertEqual([float(keys[i]['masks'][0]['radius']) for i in (0, 2)], [30000, 29982.7578125])

    def test_cloud_query_layouts_distinguish_input_from_output(self):
        fx = parse_effect((EFFECTS / 'clouds.fxo').read_bytes())
        point = next(b for b in fx.bindings.values() if 'queryInputs' in b and 'volumeQueries' in b)
        self.assertEqual((point['queryInputs'].kind, point['queryInputs'].stride), (5, 12))
        self.assertEqual((point['volumeQueries'].kind, point['volumeQueries'].stride), (6, 36))
        self.assertEqual(point['cloudDensity'].dimension, 8)
        self.assertEqual(point['rainMapTexture'].dimension, 4)
        self.assertIsNone(point['rainMapTexture'].stride)

    def test_constant_buffer_padding_and_array_stride(self):
        fx = parse_effect((EFFECTS / 'clouds.fxo').read_bytes())
        self.assertEqual(fx.constant_sizes['CloudLightpassConstants'], 48)
        colours = fx.constant_types['$Globals']['colours']
        self.assertEqual((colours.name, colours.elements, colours.stride, colours.packed_size),
                         ('float3', 7, 16, 84))
        self.assertEqual(fx.constants['$Globals']['colours'][1], 108)

    def test_rain_depth_blend_and_sampler_assignments(self):
        fx = parse_effect((EFFECTS / 'rain.fxo').read_bytes())
        i = next(i for i, (t, p, _) in enumerate(fx.passes) if (t, p) == ('rain_particles', 'reverse_depth'))
        self.assertEqual(fx.pass_states[i][1], 'DisableDepth')
        self.assertEqual(fx.pass_states[i][2], 'AlphaBlendNoAlphaWrite')
        self.assertEqual(fx.states['AlphaBlendNoAlphaWrite'][44, 1], ((2, 7),))
        self.assertEqual(fx.states['wrapSamplerState'][46, 0], ((2, 1),))
        self.assertEqual(fx.states['clampSamplerState'][46, 0], ((2, 3),))

    def test_sky_compute_resource_names_follow_compiled_bindings(self):
        data = (EFFECTS / 'simul_gpu_sky.fxo').read_bytes()
        fx = parse_effect(data)
        passes = {(tech, name): stages for tech, name, stages in fx.passes}
        offset = passes['gpu_light_table_compute', 'p0'][5]
        self.assertEqual(data[offset:offset + 4], b'DXBC')
        self.assertEqual(fx.constants['GpuSkyConstants']['texSize'], (0, 8))
        module = convert_effect(data, fx)[offset]
        self.assertEqual(module.spirv[:4], b'\x03\x02\x23\x07')
        self.assertEqual(module.bindings['GpuSkyConstants'], (0, 6))
        self.assertEqual(module.bindings['targetTexture'][1], 3)
        self.assertNotEqual(module.bindings['density_texture'], module.bindings['insc_texture'])
        with self.assertRaises(ValueError):
            parse_effect(data[:-16])

    def test_sky_graphics_pass_uses_distinct_stage_sets(self):
        data = (EFFECTS / 'sky.fxo').read_bytes()
        fx = parse_effect(data)
        stages = next(s for t, p, s in fx.passes if (t, p) == ('show_fade_table', 'p0'))
        modules = convert_effect(data, fx)
        self.assertNotEqual(modules[stages[0]].descriptor_set, modules[stages[1]].descriptor_set)
        self.assertEqual(set(stages), {0, 1})
