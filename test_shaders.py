"""Offline checks using the installed Gravel patch and build/compile."""
import struct
import tempfile
import unittest
from pathlib import Path

import cook
import global_cache
import material_pak
import materials
from shaders import ARCHIVE, GLOBAL, RECORD, U32, load_archive, read_pak, split_shader


def vulkan_descriptors(blob):
    # FVulkanCodeHeader: nested and flat packed-UB arrays, then the resource table.
    pos = 4
    for _ in range(U32.unpack_from(blob)[0] + 1):
        pos += 4 + 4 * U32.unpack_from(blob, pos)[0]
    pos += 8
    for _ in range(5):
        pos += 4 + 4 * U32.unpack_from(blob, pos)[0]
    pos += 5  # interface mask and three resource counts
    count, = U32.unpack_from(blob, pos)
    return struct.unpack_from(f'<{count}I', blob, pos + 4)


def spirv_bindings(blob):
    start = blob.index(b'\x03\x02\x23\x07')
    size, = U32.unpack_from(blob, start - 4)
    words = memoryview(blob)[start:start + size].cast('I')
    sets, bindings, types, pointers, variables = {}, {}, {}, {}, {}
    pos = 5
    while pos < len(words):
        length, op = divmod(words[pos], 65536)
        if not length or pos + length > len(words):
            raise ValueError('Invalid SPIR-V instruction length')
        args = words[pos + 1:pos + length]
        if op == 71 and args[1] in (33, 34):  # OpDecorate Binding / DescriptorSet
            target = bindings if args[1] == 33 else sets
            target[args[0]] = args[2]
        elif op in (25, 26, 30):  # OpTypeImage, OpTypeSampler, OpTypeStruct
            types[args[0]] = op
        elif op == 32:  # OpTypePointer
            pointers[args[0]] = args[2]
        elif op == 59:  # OpVariable
            variables[args[1]] = args[0]
        pos += length
    if bindings.keys() != sets.keys():
        raise ValueError('Incomplete SPIR-V descriptor decorations')
    for var, binding in bindings.items():
        yield sets[var], binding, types[pointers[variables[var]]]


class ShaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = bytes(read_pak(cook.PATCH, GLOBAL))
        # Pick a real Slate permutation with both texture and sampler bound.
        cls.slate = next(r for r in global_cache._records(cls.cache)
                         if r.name.startswith(b'TSlateElementPS')
                         and all(struct.unpack_from('<4H', cls.cache, r.parameters)[1::2]))
        archive = read_pak(cook.PATCH, ARCHIVE)
        key = cls.slate.key
        entries = load_archive(archive)
        stage, offset, packed, raw = entries[key]
        # This installed shader places ATTRIBUTE0 after SV_VertexID in register 1.
        cls.vertex = bytes.fromhex('51c992febcbcad8058fd0925cdbf4a3ac898b850')
        cls.vertex_source = split_shader(archive, entries[cls.vertex])
        cls.gbuffer = bytes.fromhex('8844aacf7046e01f93edab0ded24f49cba96a88a')
        cls.gbuffer_source = split_shader(archive, entries[cls.gbuffer])
        cls.gbuffer_stage = entries[cls.gbuffer][0]
        cls.sample = (U32.pack(1) + RECORD.pack(key, 0, packed, raw, stage)
                      + archive[offset:offset + packed])
        cls.entry = load_archive(cls.sample)[key]

    def test_uniform_graphics_pairs_preserve_bindings(self):
        # Four textures share two samplers; a later UB has two samplers for one image.
        textures = (0x1000003, 0x1000204, 0x1000405, 0x1000606, 0x2000007)
        samplers = (0x1000308, 0x1000809, 0x200010a, 0x200020b)
        t, s = cook.graphics_pairs(3, (0, 3, 7, *textures, 0xffffffff),
                                  (0, 3, 5, *samplers, 0xffffffff), (0, 1, 2))
        self.assertEqual(t, (0, 3, 7, *textures, textures[-1], 0xffffffff))
        self.assertEqual(s, (0, 3, 7, *samplers[:2], samplers[1], samplers[1],
                             *samplers[2:], 0xffffffff))

    def test_shadow_texture_without_sampler(self):
        tex = (0, 2, 0x1001202, 0xffffffff)
        empty = (0, 0, 0xffffffff)
        self.assertEqual(cook.graphics_pairs(2, tex, empty, (0, 0xaf80af0)),
                         (tex, (0, 2, 0x1000102, 0xffffffff)))
        with self.assertRaises(ValueError):
            cook.graphics_pairs(2, tex, empty, (0, 0))

    def test_truncated_archive(self):
        for end in (0, 3, 4 + RECORD.size - 1, len(self.sample) - 1):
            with self.subTest(end=end), self.assertRaises(ValueError):
                load_archive(self.sample[:end])

    def test_invalid_sizes(self):
        stage, _, packed, raw = self.entry
        for bad_packed, bad_raw in ((0, raw), (packed, packed - 1), (packed, 1 << 25)):
            data = bytearray(self.sample)
            RECORD.pack_into(data, 4, self.slate.key, 0, bad_packed, bad_raw, stage)
            with self.subTest(packed=bad_packed, raw=bad_raw), self.assertRaises(ValueError):
                load_archive(data)
        table, dx, optional = split_shader(self.sample, self.entry)
        corrupted = table + dx + optional[:-4] + U32.pack(len(optional) - 1)
        with self.assertRaises(ValueError):
            split_shader(corrupted, (stage, 0, raw, raw))

    def test_stage_mismatch(self):
        stage, offset, packed, raw = self.entry
        with self.assertRaises(ValueError):
            split_shader(self.sample, ((stage + 1) % 6, offset, packed, raw))

    def test_missing_global_key(self):
        first = next(global_cache._records(self.cache))
        with self.assertRaisesRegex(ValueError, first.key.hex()):
            global_cache.retarget_cache(self.cache, {}, {})

    def test_output_must_be_new(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'existing'
            output.mkdir()
            with self.assertRaises(FileExistsError):
                cook.cook(output)

    def test_material_map_target_and_resource_targets(self):
        with cook.BASE.open('rb') as pak:
            header = next(h for name, h in material_pak._index(pak)
                          if name == b'Engine/Content/EngineMaterials/DefaultMaterial.uasset')
            data = material_pak._read(pak, header)
        archive = read_pak(cook.BASE, ARCHIVE)
        entries = load_archive(archive)
        maps = materials.scan_materials(data, entries)
        sizes = {r.key: entries[r.key][3] + 16 for m in maps for r in m.shaders}
        sources = {r.key: (r.stage, split_shader(archive, entries[r.key]))
                   for m in maps for r in m.shaders}
        bindings = {key: slots for key, _, _, slots in cook.convert(sources)}
        converted = materials.retarget_materials(data, entries, sizes, bindings)
        self.assertEqual(len(converted), len(data))
        name = struct.pack('<I', 16) + b'DefaultMaterial\x00'
        offset = data.index(name, next(materials._exports(data))[0]) - 4
        self.assertEqual(U32.unpack_from(converted, offset)[0], 20)
        for material in maps:
            for shader in material.shaders:
                self.assertEqual(U32.unpack_from(converted, shader.resource_platform)[0], 20)
                self.assertEqual(U32.unpack_from(converted, shader.shader_platform)[0], 20)
                self.assertEqual(U32.unpack_from(converted, shader.size_offset)[0], sizes[shader.key])
        invalid = bytearray(data)
        U32.pack_into(invalid, offset, 5)
        with self.assertRaises(ValueError):
            materials.retarget_materials(invalid, entries, sizes, bindings)

    def test_light_volume_injection_uses_compiled_texture_and_sampler(self):
        with cook.BASE.open('rb') as pak:
            header = next(h for name, h in material_pak._index(pak)
                          if name == b'Engine/Content/EngineMaterials/WorldGridMaterial.uasset')
            data = material_pak._read(pak, header)
        archive = read_pak(cook.BASE, ARCHIVE)
        entries = load_archive(archive)
        records = [r for m in materials.scan_materials(data, entries) for r in m.shaders]
        sizes = {r.key: entries[r.key][3] for r in records}
        sources = {r.key: (r.stage, split_shader(archive, entries[r.key]))
                   for r in records}
        bindings = {key: slots for key, _, _, slots in cook.convert(sources)}
        converted = materials.retarget_materials(data, entries, sizes, bindings)
        key = bytes.fromhex('78719e0fe8a8e7be904bf58481131e5489287c78')
        self.assertEqual(struct.unpack_from('<4H', converted, data.index(key) - 56), (3, 1, 4, 1))

    def test_showroom_glass_direct_pairs_follow_uniform_resources(self):
        name = b'gravel/Content/assets/graphics/environments/showroom/material_instances/Hangar/Glass.uasset'
        data = next(material_pak._read(pak, h) for path, pak, h in material_pak._packages() if path == name)
        archive = read_pak(cook.PATCH, ARCHIVE)
        entries = load_archive(archive)
        records = [r for m in materials.scan_materials(data, entries) for r in m.shaders]
        sources = {r.key: (r.stage, split_shader(archive, entries[r.key]))
                   for r in records}
        bindings = {key: slots for key, _, _, slots in cook.convert(sources)}
        converted = materials.retarget_materials(data, entries, {r.key: entries[r.key][3] for r in records}, bindings)
        vs = data.index(bytes.fromhex('6fdc0348e43441f29cc8398738770708234e653a'))
        ps = data.index(bytes.fromhex('ec388296bfa1b1cfaa7e1f6bbf2d9fd1f32a4502'))
        self.assertEqual(struct.unpack_from('<4H', converted, vs - 180), (3, 1, 5, 1))
        self.assertEqual(struct.unpack_from('<4H', converted, vs - 142), (4, 1, 6, 1))
        self.assertEqual(struct.unpack_from('<4H', converted, ps - 222), (5, 1, 10, 1))
        self.assertEqual(struct.unpack_from('<4H', converted, ps - 198), (8, 1, 13, 1))

    def test_particle_vertex_factory_texel_buffer(self):
        suffix = b'/particles/environment/material_instances/Flare_MI.uasset'
        data = next(material_pak._read(pak, h) for path, pak, h in material_pak._packages()
                    if path.endswith(suffix) and path.startswith(b'Engine/Plugins/ignitionrendering/'))
        archive = read_pak(cook.PATCH, ARCHIVE)
        entries = load_archive(archive)
        records = [r for m in materials.scan_materials(data, entries) for r in m.shaders]
        sources = {r.key: (r.stage, split_shader(archive, entries[r.key]))
                   for r in records}
        converted = {k: (blob, slots) for k, _, blob, slots in cook.convert(sources)}
        output = materials.retarget_materials(data, entries, {r.key: entries[r.key][3] for r in records},
                                              {k: v[1] for k, v in converted.items()})
        key = bytes.fromhex('b89843b739fe154d46a854a27dfef5c7457cec40')
        anchor = data.index(key)
        binding, count = struct.unpack_from('<HH', output, anchor - 220)
        self.assertEqual((binding, count, vulkan_descriptors(converted[key][0])[binding]), (4, 1, 4))
        self.assertEqual(output[anchor - 230:anchor - 220], data[anchor - 230:anchor - 220])
        bad = bytearray(data)
        U32.pack_into(bad, anchor - 230, anchor + 1)
        with self.assertRaisesRegex(ValueError, 'factory'):
            materials.scan_materials(bad, entries)

    def test_buggy951_skin_velocity_current_and_previous_bones(self):
        suffix = b'/Buggy951/material_instances/mat_display951.uasset'
        with cook.PATCH.open('rb') as pak:
            header = next(h for name, h in material_pak._index(pak) if name.endswith(suffix))
            data = material_pak._read(pak, header)
        archive = read_pak(cook.PATCH, ARCHIVE)
        entries = load_archive(archive)
        records = [r for m in materials.scan_materials(data, entries) for r in m.shaders]
        keys = {r.key for r in records}
        sources = {k: (entries[k][0], split_shader(archive, entries[k])) for k in keys}
        bindings = {k: slots for k, _, _, slots in cook.convert(sources)}
        sizes = {r.key: entries[r.key][3] for r in records}
        output = materials.retarget_materials(data, entries, sizes, bindings)

        key = bytes.fromhex('de68bd33eca02563506d48893e597d13feebc1b2')
        offset = data.index(key) - 58  # FVelocityVS skin payload +18 and +22
        self.assertEqual(struct.unpack_from('<4H', data, offset), (0, 1, 1, 1))
        t0, t1 = bindings[key][0, 0], bindings[key][0, 1]
        self.assertEqual((t0, t1), (3, 4))
        self.assertEqual(struct.unpack_from('<4H', output, offset), (t0, 1, t1, 1))

    def test_resource_only_uniform_slot(self):
        (_, _, blob, direct), = cook.convert({self.gbuffer: (self.gbuffer_stage, self.gbuffer_source)})
        self.assertNotIn((0, 0), direct)  # the uniform buffer supplies it
        self.assertNotIn((3, 0), direct)
        (rows, _), = cook.compile_modules([(0, self.gbuffer_source[1])])
        slots = {row[:2]: i for i, row in enumerate(rows)}
        self.assertEqual(struct.unpack_from('<II', blob, 8), (4, 2))
        pos = 16
        streams = []
        for _ in range(5):
            length, = U32.unpack_from(blob, pos)
            streams.append(struct.unpack_from(f'<{length}I', blob, pos + 4))
            pos += 4 + length * 4
        self.assertEqual(streams[0], (0, 0, 3, 0x02000000 | slots[0, 0], 0xffffffff))
        self.assertEqual(streams[2], (0, 0, 3, 0x02001200 | slots[3, 0], 0xffffffff))
        self.assertEqual(streams[4], (0, 0, 0x01010000))

    def test_shader_after_two_named_uniform_copies(self):
        key = bytes.fromhex('ec737ba8a8ed4c49f976d025e025a2364a7bd233')
        archive = read_pak(cook.PATCH, ARCHIVE)
        entry = load_archive(archive)[key]
        (_, _, blob, _), = cook.convert({key: (entry[0], split_shader(archive, entry))})
        # The shipping reader reaches the copy count at 107 for this permutation.
        self.assertEqual(struct.unpack_from('<4I', blob, 95), (0, 1, 0x10001, 2))
        self.assertEqual(struct.unpack_from('<HBBBHH', blob, 111), (0, 1, 1, ord('h'), 0, 236))
        self.assertEqual(struct.unpack_from('<HBBBHH', blob, 120), (0, 2, 2, ord('h'), 0, 16))
        label = key.hex().encode() + b'\0'
        self.assertEqual(blob[129:239], cook.array(label) + key + cook.array(label))
        self.assertEqual(U32.unpack_from(blob, 243)[0], 0x07230203)

    def test_vertex_attribute_after_system_value(self):
        (_, _, blob, _), = cook.convert({self.vertex: (0, self.vertex_source)})
        self.assertEqual(cook.interface_mask(self.vertex_source[1], 0), 1)
        start = blob.index(b'\x03\x02\x23\x07')
        words = memoryview(blob)[start:start + U32.unpack_from(blob, start - 4)[0]].cast('I')
        locations = {}
        inputs = set()
        pos = 5
        while pos < len(words):
            length, op = divmod(words[pos], 65536)
            self.assertGreater(length, 0)
            if op == 71 and words[pos + 2] == 30:
                locations[words[pos + 1]] = words[pos + 3]
            if op == 59 and words[pos + 3] == 1:
                inputs.add(words[pos + 2])
            pos += length
        self.assertEqual([locations[i] for i in inputs & locations.keys()], [0])

    def test_compute_resource_registers_use_distinct_descriptors(self):
        archive = read_pak(cook.PATCH, ARCHIVE)
        entries = load_archive(archive)
        layouts = {b'FClearBufferReplacementCS': {6: 5},
                   b'FGPUMorphNormalizeCS': {0: 5},
                   b'FGPUMorphUpdateCS': {0: 5, 22: 4, 26: 4},
                   b'TLightGridInjectionCS<true>': {6: 4, 82: 5, 90: 5, 98: 5},
                   b'FLightGridCompactCS': {14: 5, 22: 5, 86: 4, 94: 4, 106: 5}}
        data = bytearray(self.cache)
        for record in global_cache._records(self.cache):
            if record.name not in layouts:
                continue
            source = split_shader(archive, entries[record.key])
            (_, _, blob, slots), = cook.convert({record.key: (record.stage, source)})
            global_cache._remap_resources(data, record, slots)
            descriptors = vulkan_descriptors(blob)
            used = set()
            for offset, kind in layouts.pop(record.name).items():
                register, = struct.unpack_from('<H', self.cache, record.parameters + offset)
                index, count = struct.unpack_from('<HH', data, record.parameters + offset)
                self.assertEqual(index, slots[0 if kind == 4 else 1, register])
                self.assertEqual((descriptors[index], count), (kind, 1))
                self.assertNotIn(index, used)
                used.add(index)
        self.assertFalse(layouts)

    def test_light_shafts_depth_after_two_uniforms(self):
        archive = read_pak(cook.PATCH, ARCHIVE)
        entries = load_archive(archive)
        data = bytearray(self.cache)
        variants = {b'TDownsampleLightShaftsPixelShaderLightType_Directionaltrue': (100,),
                    b'TDownsampleLightShaftsPixelShaderLightType_Directionalfalse': (100, 80)}
        for record in global_cache._records(self.cache):
            if record.name not in variants:
                continue
            source = split_shader(archive, entries[record.key])
            (_, _, blob, slots), = cook.convert({record.key: (record.stage, source)})
            global_cache._remap_resources(data, record, slots)
            descriptors = vulkan_descriptors(blob)
            used = set()
            for offset in variants.pop(record.name):
                image, images, sampler, samplers = struct.unpack_from('<4H', data, record.parameters + offset)
                self.assertEqual((descriptors[image], images, descriptors[sampler], samplers), (1, 1, 0, 1))
                self.assertTrue(used.isdisjoint((image, sampler)))
                used.update((image, sampler))
        self.assertFalse(variants)

    def test_loading_screen_sampler_does_not_overwrite_uniform(self):
        record = next(r for r in global_cache._records(self.cache) if r.name == b'FSimpleElementPS')
        archive = read_pak(cook.PATCH, ARCHIVE)
        source = split_shader(archive, load_archive(archive)[record.key])
        (_, _, blob, slots), = cook.convert({record.key: (record.stage, source)})
        data = bytearray(self.cache)
        global_cache._remap_resources(data, record, slots)
        pos = record.parameters
        self.assertEqual(struct.unpack_from('<4H', data, pos), (2, 1, 3, 1))
        self.assertEqual(struct.unpack_from('<2H', data, pos + 20), (1, 1))
        self.assertEqual(data[pos + 8:pos + 20], self.cache[pos + 8:pos + 20])
        self.assertEqual(vulkan_descriptors(blob)[3], 0)

    def test_distortion_scene_and_offset_images_do_not_alias_uniforms(self):
        archive = read_pak(cook.PATCH, ARCHIVE)
        entries = load_archive(archive)
        data = bytearray(self.cache)
        expected = {b'TDistortionApplyScreenPSfalse': (2, 1, 4, 1, 1, 1, 3, 1),
                    b'TDistortionApplyScreenPStrue': (2, 1, 0, 0, 3, 1, 0, 0),
                    b'TDistortionMergePSfalse': (0, 1, 1, 1),
                    b'TDistortionMergePStrue': (1, 1, 0, 0)}
        for record in global_cache._records(self.cache):
            if record.name not in expected:
                continue
            source = split_shader(archive, entries[record.key])
            (_, _, blob, slots), = cook.convert({record.key: (record.stage, source)})
            global_cache._remap_resources(data, record, slots)
            fields = expected.pop(record.name)
            pos = record.parameters
            self.assertEqual(struct.unpack_from(f'<{len(fields)}H', data, pos), fields)
            descriptors = vulkan_descriptors(blob)
            for i in range(0, len(fields), 4):
                self.assertIn(descriptors[fields[i]], (1, 2))
                if fields[i + 3]:
                    self.assertEqual(descriptors[fields[i + 2]], 0)
            tail = slice(pos + len(fields) * 2, pos + record.parameter_bytes)
            self.assertEqual(data[tail], self.cache[tail])
        self.assertFalse(expected)

    def test_scene_capture_keeps_scene_texture_and_depth_separate(self):
        record = next(r for r in global_cache._records(self.cache) if r.name == b'FCopySceneColorToCubeFacePS')
        archive = read_pak(cook.PATCH, ARCHIVE)
        source = split_shader(archive, load_archive(archive)[record.key])
        (_, _, blob, slots), = cook.convert({record.key: (record.stage, source)})
        data = bytearray(self.cache)
        global_cache._remap_resources(data, record, slots)
        pos = record.parameters
        self.assertEqual(struct.unpack_from('<4H', data, pos + 20), (2, 1, 4, 1))
        self.assertEqual(struct.unpack_from('<4H', data, pos + 146), (3, 1, 5, 1))
        self.assertEqual(data[pos + 28:pos + 146], self.cache[pos + 28:pos + 146])
        self.assertEqual(vulkan_descriptors(blob)[2:], (1, 1, 0, 0))

    def test_log_luminance_reads_both_images_without_sampler(self):
        name = b'FPostProcessLogLuminance2ExposureScalePS'
        record = next(r for r in global_cache._records(self.cache) if r.name == name)
        archive = read_pak(cook.PATCH, ARCHIVE)
        source = split_shader(archive, load_archive(archive)[record.key])
        (_, _, blob, slots), = cook.convert({record.key: (record.stage, source)})
        data = bytearray(self.cache)
        global_cache._remap_resources(data, record, slots)
        pos = record.parameters
        self.assertEqual(struct.unpack_from('<4H', data, pos + 26), (1, 1, 0, 0))
        self.assertEqual(struct.unpack_from('<2H', data, pos + 166), (2, 1))
        self.assertEqual(data[pos + 170:pos + 182], self.cache[pos + 170:pos + 182])
        self.assertEqual(vulkan_descriptors(blob)[1:], (1, 1))

    def test_screen_parameters_skip_constants_and_bind_texture_sampler(self):
        archive = read_pak(cook.PATCH, ARCHIVE)
        entries = load_archive(archive)
        data = bytearray(self.cache)
        for name, offset in ((b'THZBBuildPS<0>', 38), (b'THZBBuildPS<1>', 74),
                             (b'FPostProcessPassThroughPS', 26), (b'FCopySceneColorPS', 0),
                             (b'FPostProcessBasicEyeAdaptationSetupPS', 26),
                             (b'FCopyCubemapToCubeFacePS', 6), (b'FAccumulateCubeFacesPS', 6),
                             (b'TCubeFilterPS<0>', 18), (b'TCubeFilterPS<1>', 18),
                             (b'FCubeFilterPS', 18),
                             (b'FComputeBrightnessPS', 0), (b'FCopyDiffuseIrradiancePS', 12),
                             (b'FAccumulateDiffuseIrradiancePS', 12),
                             (b'FScreenPS', 0), (b'FScreenPS_OSE', 0)):
            r = next(r for r in global_cache._records(self.cache) if r.name == name)
            source = split_shader(archive, entries[r.key])
            (_, _, blob, slots), = cook.convert({r.key: (r.stage, source)})
            global_cache._remap_resources(data, r, slots)
            pos = r.parameters + offset
            self.assertEqual(data[r.parameters:pos], self.cache[r.parameters:pos])
            texture, nt, sampler, ns = struct.unpack_from('<4H', data, pos)
            descriptors = vulkan_descriptors(blob)
            self.assertEqual((descriptors[texture], nt, descriptors[sampler], ns), (1, 1, 0, 1))

    def test_every_global_parameter_reaches_its_compiled_binding(self):
        archive = read_pak(cook.PATCH, ARCHIVE)
        entries = load_archive(archive)
        records = list(global_cache._records(self.cache))
        sources = {r.key: (r.stage, split_shader(archive, entries[r.key])) for r in records}
        bindings = {key: slots for key, _, _, slots in cook.convert(sources)}
        # Raises on any directly bound register that no parameter field supplies.
        data = global_cache.retarget_cache(self.cache, {key: 1 for key in sources}, bindings)
        # Offsets with t, s or u from the PE's Bind names and Serialize order.
        expected = {
            b'FPostProcessUpscalePS0': '46t 50s',
            b'FPostProcessUpscalePS1': '26t 30s',
            b'FPostProcessAntiAliasingPS1': '26t 30s',
            b'FPostProcessTemporalAACS0': '26t 30s 46t 50s 86t 90s 186t 190s 218t 318u 324t',
            b'FPostProcessTonemapCS_EyeAdaption8': '26t 30s 46t 50s 170u 186t 246t 250s 326t',
            b'FPostProcessMotionBlurCS4': '4u 40t 44s 80t 84s 100t 104s',
            b'FPostProcessDownsampleCS2': '26t 30s 186t 190s 318u',
            b'FPostProcessAmbientOcclusionCS014': '52t 56s 72t 76s 92t 96s 192t 196s 324t 328s 332u',
            b'FPostProcessAmbientPS': '172t 176s 312t 316s 332t 336s',
            b'TFilterCS321': '6t 12u 16s 20t 24s',
            b'FLUTBlenderCS<2>': '4u 22t 26s',
            b'FReflectionApplyPS0010': '36s 40t',
            b'TStandardDeferredReflectionPS<true>': '40t 44s 68t 72s',
            b'FPlanarReflectionPS': '60t 64s 88t 92s',
            b'TOnePassPointShadowProjectionPS<5>': '20t 24s 146t 150s',
            b'TInjectShadowedLocalLightPStruefalsefalse': '114t 118s 122t 126s 148t 152s',
            b'TAtmosphericFogPS<EAtmosphereRenderFlag::E_DisableSunDisk>': '20t 24s 56t 60s 64t 68s 72t 76s 80t 84s',
            b'TVolumetricFogLightScatteringCStruetrue': '0t 4t 8s 12t 20t 32u 90t 94t 102t 168t 172s 242t 246t'
                                                        ' 250t 254t 258s 328t 332s',
            b'FTranslucencyNearestDepthNeighborUpsamplingPS': '6t 10t 14t 18s 22s',
            b'FPostProcessSubsurfaceSetupPS11': '0s 26t 30s 198t',
            b'FPostProcessSubsurfaceSetupPS01': '26t 30s 186t 190s',
            b'TPostProcessSubsurfacePS22': '26t 30s 318t',
            b'FTiledDeferredLightingCS1': '32t 126t 130s 150u 154t',
            b'FRayTracedShadowHeightfieldsPS': '0t 10t 14t 22s 34t 42t 58t 62s 90t 98t',
            b'TCapsuleShadowingCSShapeShadow_IndirectTiledCullingIPT_CapsuleShapes': '4u 12u 96t 100s 234t 254t',
        }
        for record in records:
            if fields := expected.pop(record.name, None):
                self._check_fields(record.name, self.cache, data, record.parameters, bindings[record.key], fields)
        self.assertFalse(expected)

    def _check_fields(self, name, source, output, start, slots, fields):
        for field in fields.split():
            with self.subTest(name=name, field=field):
                pos = start + int(field[:-1])
                register, bound = struct.unpack_from('<HH', source, pos)
                self.assertEqual(bound, 1)
                self.assertEqual(struct.unpack_from('<HH', output, pos), (slots['tu s'.index(field[-1]), register], 1))

    def test_parameter_fields_without_a_known_layout(self):
        # A constant, texture and sampler zero, a uniform with index one, then texture and output one.
        fields = struct.pack('<14H', 64, 16, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1)
        slots = {(0, 0): 2, (3, 0): 5, (0, 1): 3, (1, 1): 4}
        data = bytearray(fields)
        global_cache.remap_parameters(data, 0, len(data), (), slots, {0, 1})
        self.assertEqual(struct.unpack('<14H', data), (64, 16, 0, 2, 1, 5, 1, 1, 1, 0, 3, 1, 4, 1))
        # An explicit order wins over texture, sampler, output.
        data = bytearray(fields)
        global_cache.remap_parameters(data, 0, len(data), ((6, 3), (10, 0)), slots, {0, 1})
        self.assertEqual(struct.unpack_from('<4H', data, 6), (5, 1, 2, 1))
        with self.assertRaisesRegex(ValueError, 'register 7'):
            global_cache.remap_parameters(bytearray(fields), 0, len(fields), (), {**slots, (0, 7): 6}, {0, 1})
        with self.assertRaisesRegex(ValueError, 'register 1'):
            global_cache.remap_parameters(bytearray(fields), 0, len(fields), (), slots, set())

    def _retarget_package(self, suffix):
        data = next(material_pak._read(pak, h) for name, pak, h in material_pak._packages() if name.endswith(suffix))
        base, patch = read_pak(cook.BASE, ARCHIVE), read_pak(cook.PATCH, ARCHIVE)
        entries, patched = load_archive(base), load_archive(patch)
        records = [r for m in materials.scan_materials(data, entries | patched) for r in m.shaders]
        sources = {r.key: (r.stage, split_shader(patch, patched[r.key]) if r.key in patched
                           else split_shader(base, entries[r.key])) for r in records}
        bindings = {key: slots for key, _, _, slots in cook.convert(sources)}
        output = materials.retarget_materials(data, entries | patched, {key: 1 for key in sources}, bindings)
        return data, output, bindings

    def test_material_fields_hidden_by_order_or_uniforms(self):
        # Offsets precede the shader's output key.
        for suffix, key, fields in (
                (b'/GravelGauge/GaugeSheet.uasset', '3cf0ff058f5cc384d0dca757c40507dfcee6b305', '-8s -4t'),
                (b'/showroom/MonitorPlastic.uasset', '2a83cbb6c471578e40dd53f72b71507c6558f866', '-32u -24u -16u -8u'),
                (b'/MASTER_light_function.uasset', 'a62095e8690ae40dc0c5593c63e2dffab7083247',
                 '-64t -54t -50t -46t -42s -20t -16s'),
                (b'/EngineMaterials/WorldGridMaterial.uasset', 'd721b323aea7f448be9f922eea1e64e2b1471ae4', '-54t')):
            data, output, bindings = self._retarget_package(suffix)
            key = bytes.fromhex(key)
            self._check_fields(suffix, data, output, data.index(key), bindings[key], fields)

    def test_masked_particle_uses_all_four_lighting_volumes(self):
        data, output, bindings = self._retarget_package(b'/environment/material_instances/Smoke_8x8_MI.uasset')
        checked = 0
        for key, slots in bindings.items():
            pos = data.find(key) - 134
            fields = struct.unpack_from('<16H', data, pos)
            if fields[1::2] != (1,) * 8 or fields[::4] != fields[2::4] or any(
                    (kind, base) not in slots for base in fields[::4] for kind in (0, 3)):
                continue
            expected = [value for base in fields[::4] for value in (slots[0, base], 1, slots[3, base], 1)]
            self.assertEqual(struct.unpack_from('<16H', output, pos), tuple(expected))
            checked += 1
        self.assertGreater(checked, 0)

    def test_slate_compiler_bindings(self):
        source = split_shader(self.sample, self.entry)
        result, = cook.convert({self.slate.key: (self.slate.stage, source)})
        key, stage, blob, slots = result
        self.assertEqual((key, stage), (self.slate.key, self.slate.stage))
        descriptors = vulkan_descriptors(blob)
        reflected = list(spirv_bindings(blob))
        self.assertCountEqual([binding for _, binding, _ in reflected], range(len(descriptors)))
        texture, _, sampler, _ = struct.unpack_from('<4H', self.cache, self.slate.parameters)
        resource_types = {binding: op for _, binding, op in reflected}
        self.assertEqual(resource_types[slots[0, texture]], 25)
        self.assertEqual(resource_types[slots[3, sampler]], 26)
        for descriptor_set, binding, op in reflected:
            self.assertEqual(descriptor_set, stage)
            # A separate sampled image can also occupy a combined image/sampler slot.
            self.assertIn(descriptors[binding], {25: (1, 2), 26: (0,), 30: (6,)}[op])


if __name__ == '__main__':
    unittest.main()
