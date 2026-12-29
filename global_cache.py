"""Gravel UE 4.17 global shader maps, little-endian cooked BMSG format."""
import zlib
from struct import Struct
from typing import NamedTuple

_INT = Struct('<i')
_SHADER = Struct('<20sIIi')  # source hash, frequency, platform, uniform count
_BINDING = Struct('<HI')    # base index, serialized bool
_RESOURCE = Struct('<II20siiii')  # target, output key, instructions, samplers, raw size, shared
_NONE = b'\x05\0\0\0None\0'
_ZERO_HASH = bytes(20)
_GLOBAL_TYPES = _NONE + _NONE + _ZERO_HASH  # no pipeline or vertex factory
_PCD3D_SM5 = 0
_VULKAN_SM5 = 20
_PAIR = Struct('<HH')
_SRV, _UAV, _SAMPLER = 0, 1, 3  # compiler register kinds


class _Record(NamedTuple):
    stage: int
    key: bytes
    code: bytes
    shader_platform: int
    resource_platform: int
    size_offset: int
    name: bytes
    parameters: int
    parameter_bytes: int
    uniforms: frozenset[int]


def _name(data, pos, end):
    if pos + 4 > end:
        raise ValueError(f'Missing name length at {pos:#x}')
    length, = _INT.unpack_from(data, pos)
    stop = pos + 4 + length
    if length < 2 or stop > end or data[stop - 1] != 0:
        raise ValueError(f'Invalid ANSI name at {pos:#x}')
    name = data[pos + 4:stop - 1]
    if not name.isascii() or b'\0' in name:
        raise ValueError(f'Unsupported name at {pos:#x}')
    return name, stop


def _inline(data, pos, end, raw_size):
    if pos + 4 > end:
        raise ValueError('Missing inline shader array')
    size, = _INT.unpack_from(data, pos)
    pos += 4
    if not 0 < size <= raw_size or pos + size != end:
        raise ValueError('Invalid inline shader length')
    if size == raw_size:
        return data[pos:end]
    stream = zlib.decompressobj()
    try:
        code = stream.decompress(memoryview(data)[pos:end], raw_size + 1)
    except zlib.error as exc:
        raise ValueError('Invalid compressed shader') from exc
    if len(code) != raw_size or not stream.eof or stream.unused_data:
        raise ValueError('Incomplete or oversized inline shader')
    return code


def _records(data):
    if len(data) < 12 or data[:4] != b'BMSG':
        raise ValueError('Expected a cooked BMSG shader map')
    count, = _INT.unpack_from(data, 4)
    if count <= 0:
        raise ValueError('Invalid shader count')
    names = set()
    resources = {}
    map_id = None
    pos = 8
    for _ in range(count):
        name, after_name = _name(data, pos, len(data) - 8)
        end, = _INT.unpack_from(data, after_name)
        body = after_name + 4
        if name in names or not body < end <= len(data) - 4:
            raise ValueError(f'Duplicate shader or invalid absolute end at {pos:#x}')
        names.add(name)

        # The type-specific parameter prefix has no length. Synchronize on the
        # complete global identity, including the repeated serialized type name.
        marker = _GLOBAL_TYPES + data[pos:after_name]
        anchor = data.find(marker, body + 40, end)
        if anchor < 0 or (anchor - body) % 2 or data.find(marker, anchor + 1, end) >= 0:
            raise ValueError(f'Missing or ambiguous global shader identity at {body:#x}')
        key = data[anchor - 40:anchor - 20]
        global_hash = data[anchor - 20:anchor]
        shader = anchor + len(marker)
        if shader + _SHADER.size > end:
            raise ValueError(f'Truncated shader at {shader:#x}')
        source, stage, platform, uniforms = _SHADER.unpack_from(data, shader)
        if map_id is None:
            map_id = global_hash, platform
        if (map_id != (global_hash, platform) or _ZERO_HASH in (key, global_hash, source)
                or stage > 5 or platform not in (_PCD3D_SM5, _VULKAN_SM5) or uniforms < 0):
            raise ValueError(f'Invalid shader identity or target at {shader:#x}')

        pos = shader + _SHADER.size
        indices = set()
        for _ in range(uniforms):
            _, pos = _name(data, pos, end - _BINDING.size)
            index, bound = _BINDING.unpack_from(data, pos)
            if bound != 1 or index == 0xffff:
                raise ValueError(f'Unsupported uniform binding at {pos:#x}')
            indices.add(index)
            pos += _BINDING.size
        if not data.startswith(_NONE, pos, end):
            raise ValueError(f'Unsupported specialized shader resource at {pos:#x}')
        resource = pos + len(_NONE)
        pos = resource + _RESOURCE.size
        if pos > end:
            raise ValueError(f'Truncated resource at {resource:#x}')
        freq, target, output, instructions, samplers, raw_size, shared = _RESOURCE.unpack_from(data, resource)
        if ((freq, target, output) != (stage, platform, key) or instructions < 0
                or samplers < 0 or raw_size <= 0 or shared not in (0, 1)):
            raise ValueError(f'Invalid shader resource at {resource:#x}')
        identity = stage, raw_size, shared
        if resources.setdefault(key, identity) != identity:
            raise ValueError(f'Conflicting resources for {key.hex()}')
        if shared and pos != end:
            raise ValueError(f'Unexpected bytes after shared resource at {pos:#x}')
        code = b'' if shared else _inline(data, pos, end, raw_size)
        # Win64 0x1408d6b70 serializes two u32s at both 0x1408fd922 and
        # 0x1408fd4f5. The platform is the second word, not a packed bitfield.
        yield _Record(stage, key, code, shader + 24, resource + 4, pos - 8,
                      name, body, anchor - 40 - body, frozenset(indices))
        pos = end
    if pos + 4 != len(data) or _INT.unpack_from(data, pos)[0] != 0:
        raise ValueError('Expected an empty pipeline array and no trailing data')


def parse_cache(data: bytes) -> list[tuple[int, bytes, bytes]]:
    """Return (frequency, original key, inline code) in map order; shared code is b''."""
    return [(r.stage, r.key, r.code) for r in _records(data)]


def _texture_pairs(*offsets):
    return tuple(field for pos in offsets for field in ((pos, _SRV), (pos + 4, _SAMPLER)))


def _bound_fields(data, start, stop):
    # A u16 of one is a resource count, a bound uniform or register one. Constants
    # use multiples of four, so the parity of a run of ones locates each base.
    fields = {}
    words = memoryview(data)[start + (stop - start) % 2:stop].cast('H')
    first = stop - 2 * len(words)
    i = 0
    while i < len(words):
        end = i
        while end < len(words) and words[end] == 1:
            end += 1
        for base in range(i - (end - i) % 2, end, 2):
            after = words[base + 2] if base + 2 < len(words) else None
            fields.setdefault(words[base], []).append((first + 2 * base, after))
        i = end + 1
    return fields


def remap_parameters(data, start, stop, known, slots, uniforms):
    """Move every directly bound D3D register in data[start:stop] to its Vulkan binding.

    FShaderResourceParameter stores BaseIndex and NumResources as u16s. `known` lists
    (offset, register kind) where a register alone does not identify the field. Any other
    is taken as texture, then sampler, then output. Unresolved registers are an error.
    """
    missing = set(slots)
    seen = set()
    writes = []
    for pos, kind in known:
        base, count = _PAIR.unpack_from(data, pos)
        seen.add(pos)
        if count:
            if count != 1 or (kind, base) not in slots:
                raise ValueError(f'Unsupported resource binding at {pos:#x}')
            missing.discard((kind, base))
            writes.append((pos, slots[kind, base]))
    bound = _bound_fields(data, start, stop) if missing else {}
    for base in {base for _, base in missing}:
        kinds = [kind for kind in (_SRV, _SAMPLER, _UAV) if (kind, base) in missing]
        fields = [field for field in bound.get(base, ()) if field[0] not in seen]
        if len(fields) != len(kinds):
            # Uniform parameters are a base and a 32-bit one.
            fields = [field for field in fields if field[1] != 0 or base not in uniforms]
        if len(fields) != len(kinds):
            raise ValueError(f'Cannot locate register {base} in the parameters at {start:#x}')
        writes.extend((pos, slots[kind, base]) for (pos, _), kind in zip(fields, kinds))
    for pos, slot in writes:
        _PAIR.pack_into(data, pos, slot, 1)


def _remap_resources(result, record, slots):
    name = record.name
    srv, uav, sampler = _SRV, _UAV, _SAMPLER
    if name.startswith(b'TSlateElementPS'):
        if record.parameter_bytes != 26:
            raise ValueError(f'Unexpected Slate parameters for {name!r}')
        fields = ((0, srv), (4, sampler))
    elif name == b'FSlatePostProcessDownsamplePS':
        fields = ((6, srv), (10, sampler))
    elif name == b'FSlatePostProcessBlurPS':
        fields = ((24, srv), (28, sampler))
    elif name in (b'FSimpleElementPS', b'FSimpleElementAlphaOnlyPS', b'FSimpleElementGammaAlphaOnlyPS',
                  b'FSimpleElementGammaPS_Linear', b'FSimpleElementGammaPS_SRGB',
                  b'FSimpleElementMaskedGammaPS_Linear', b'FSimpleElementMaskedGammaPS_SRGB'):
        fields = _texture_pairs(0) + ((20, srv),)
    elif name in (b'FSimpleElementDistanceFieldGammaPS', b'FSimpleElementTexture2DPreviewPS',
                  b'FSimpleElementColorChannelMaskPS', b'FSimpleElementNormalMapPS', b'FSimpleElementHitProxyPS'):
        fields = _texture_pairs(0)
    elif name.startswith(b'THZBBuildPS<'):
        fields = _texture_pairs(38, 74)
    elif name == b'FDownsampleSceneDepthPS':
        fields = _texture_pairs(38)
    elif name == b'FHZBTestPS':
        fields = _texture_pairs(12, 20, 28)
    elif name.startswith(b'FPostProcessAmbientOcclusionPS'):
        fields = _texture_pairs(32, 52, 72, 92, 192, 324)
    elif name.startswith(b'FPostProcessAmbientOcclusionSetupPS'):
        fields = _texture_pairs(26, 46, 186)
    elif name == b'FPostProcessBasePassAOPS':
        fields = _texture_pairs(292)
    elif name.startswith(b'TParticleSimulationPS<'):
        fields = _texture_pairs(*range(0, 88, 8))
        if name == b'TParticleSimulationPS<PCM_DistanceField>':
            fields += ((124, srv), (128, srv), (132, srv), (136, srv), (140, sampler))
    elif name == b'FParticleSimVisualizePS':
        fields = _texture_pairs(6, 14)
    elif name in (b'FGPUMorphUpdateCS', b'FGPUMorphNormalizeCS'):
        # Both start with the output UAV; only Update has inputs after three constants.
        fields = ((0, uav),)
        if name == b'FGPUMorphUpdateCS':
            fields += ((22, srv), (26, srv))
    elif name in (b'FParticleSortKeyGenCS', b'FParticleBoundsCS'):
        fields = ((0, srv), (4, srv), (12, uav))
        if name == b'FParticleSortKeyGenCS':
            fields += ((16, uav),)
    elif name == b'FCopyStencilToLightingChannelsPS':
        fields = ((0, srv),)
    elif name.startswith(b'TDynamicSkyLightDiffusePS'):
        # The sky texture follows its sampler, unlike the scene input pairs.
        fields = ((36, sampler), (40, srv)) + _texture_pairs(126, 146, 154)
    elif name.startswith(b'TDeferredLightPS'):
        fields = _texture_pairs(20, 126, 146, 154, 162) + ((170, srv),)
    elif name.startswith((b'FShadowProjectionPS', b'TDirectionalPercentageCloserShadowProjectionPS')):
        fields = _texture_pairs(20, 164)
    elif name.startswith(b'TExponentialHeightFogPS'):
        fields = _texture_pairs(20, 56, 88, 126)
    elif name.startswith(b'TDownsampleLightShaftsPixelShader'):
        fields = _texture_pairs(80, 100)
    elif name == b'FBlurLightShaftsPixelShader':
        fields = _texture_pairs(72)
    elif name == b'FFinishOcclusionPixelShader':
        fields = _texture_pairs(66)
    elif name == b'FApplyLightShaftsPixelShader':
        fields = _texture_pairs(0)
    elif name == b'FPostProcessBloomSetupVS':
        fields = ((166, srv),)
    elif name in (b'FPostProcessPassThroughPS', b'FPostProcessBasicEyeAdaptationSetupPS') or name.startswith(
            (b'FPostProcessBloomSetupPS', b'FPostProcessBloomSetupSmallPS')):
        fields = _texture_pairs(26)
    elif name == b'FPostProcessBloomSetupCS':
        fields = _texture_pairs(26) + ((166, srv), (176, uav))
    elif name == b'FFilterTranslucentVolumePS':
        fields = _texture_pairs(6, 14)
    elif name == b'FComputeBrightnessPS':
        fields = _texture_pairs(0)
    elif name in (b'FCopyCubemapToCubeFacePS', b'FAccumulateCubeFacesPS'):
        fields = _texture_pairs(6)
    elif name in (b'FCopyDiffuseIrradiancePS', b'FAccumulateDiffuseIrradiancePS'):
        fields = _texture_pairs(12)
    elif name in (b'FCubeFilterPS', b'TCubeFilterPS<0>', b'TCubeFilterPS<1>'):
        fields = _texture_pairs(18)
    elif name == b'FCopySceneColorToCubeFacePS':
        fields = _texture_pairs(20, 146)
    elif name.startswith(b'TReflectionEnvironmentTiledDeferredCS'):
        fields = (_texture_pairs(126, 146, 182, 190, 204, 218)
                  + ((32, srv), (154, srv), (158, srv), (166, uav), (254, srv), (262, srv)))
    elif name.startswith(b'FReflectionApplyPS'):
        # DirectionalOcclusionSampler also precedes its texture here.
        fields = ((36, sampler), (40, srv)) + _texture_pairs(126, 146, 160, 174, 182, 190, 198)
    elif name.startswith((b'FPostProcessTemporalAAPS', b'FPostProcessScreenSpaceReflectionsPS',
                          b'FPostProcessMotionBlurPS', b'FPostProcessDownsamplePS')):
        fields = _texture_pairs(26, 46, 66, 86, 186)
    elif name.startswith((b'FPostProcessCircleDOFSetupPS', b'FPostProcessDOFSetupPS')):
        # Setup serializes the depth sampler first and its texture after scene inputs.
        fields = ((0, sampler), (26, srv), (30, sampler), (198, srv))
    elif name.startswith((b'FPostProcessCircleDOFDilatePS', b'FPostProcessBokehDOFVS')):
        fields = _texture_pairs(26)
    elif name.startswith(b'FPostProcessCircleDOFPS'):
        fields = _texture_pairs(26, 46)
    elif name.startswith(b'FPostProcessCircleDOFRecombinePS'):
        fields = _texture_pairs(26, 46, 186)
    elif name.startswith(b'FPostProcessDOFRecombinePS'):
        fields = _texture_pairs(26, 46, 66, 86, 186)
    elif name == b'PostProcessBokehDOFSetupPS':
        fields = _texture_pairs(26, 186)
    elif name == b'FRCPassPostProcessBokehDOFSetupCS':
        fields = _texture_pairs(26, 186) + ((318, uav),)
    elif name.startswith(b'FPostProcessBokehDOFRecombineCS'):
        fields = _texture_pairs(40, 60, 80, 206) + ((4, uav), (338, srv), (342, sampler), (346, sampler))
    elif name.startswith(b'FPostProcessBokehDOFRecombinePS'):
        fields = _texture_pairs(26, 46, 66, 192) + ((324, srv), (328, sampler), (332, sampler))
    elif name.startswith(b'TPostProcessTonemapVS'):
        fields = ((172, srv),)
    elif name.startswith(b'FPostProcessTonemapPS'):
        fields = _texture_pairs(26, 46, 210)
    elif name == b'FPostProcessVelocityFlattenCS':
        fields = ((26, srv), (46, srv), (172, uav), (178, uav))
    elif name == b'FPostProcessVelocityGatherCS':
        fields = ((26, srv), (172, uav))
    elif name == b'FPostProcessHistogramCS':
        fields = ((26, srv), (166, uav))
    elif name == b'FPostProcessHistogramReducePS':
        fields = _texture_pairs(26) + ((172, srv),)
    elif name == b'FPostProcessLogLuminance2ExposureScalePS':
        fields = ((26, srv), (166, srv))
    elif name in (b'FPostProcessEyeAdaptationPS', b'FPostProcessVelocityScatterVS'):
        fields = ((26, srv),)
    elif name == b'FPostProcessEyeAdaptationCS':
        fields = ((26, srv), (170, uav))
    elif name.startswith((b'TFilterPS', b'TDistortionApplyScreenPS')):
        fields = _texture_pairs(0, 8)
    elif name in (b'FScreenPS', b'FScreenPS_OSE', b'FCopySceneColorPS') or name.startswith(b'TDistortionMergePS'):
        fields = _texture_pairs(0)
    elif name.startswith(b'FLUTBlenderPS<'):
        fields = _texture_pairs(*range(8, record.parameter_bytes - 270, 8))
    elif name in (b'FPostProcessLensBlurPS', b'FPostProcessBokehDOFPS'):
        fields = _texture_pairs(166)
    elif name.startswith(b'FPostProcessLens'):
        fields = _texture_pairs(26, 46)
    elif name.startswith(b'FClear') and b'Replacement' in name and record.stage == 5:
        if record.parameter_bytes not in (10, 16):
            raise ValueError(f'Unexpected clear parameters for {name!r}')
        fields = ((record.parameter_bytes - 4, uav),)
    elif name.startswith(b'TLightGridInjectionCS<') or name == b'FLightGridCompactCS':
        if record.parameter_bytes != 110:
            raise ValueError(f'Unexpected light grid parameters for {name!r}')
        fields = ((6, srv), (14, uav), (22, uav), (82, uav), (86, srv),
                  (90, uav), (94, srv), (98, uav), (106, uav))
    else:
        fields = next((fields for prefix, fields in _FIELDS.items() if name.startswith(prefix)), ())
    start = record.parameters
    stop = start + record.parameter_bytes
    if any(offset + _PAIR.size > record.parameter_bytes for offset, _ in fields):
        raise ValueError(f'Truncated parameters for {name!r}')
    try:
        remap_parameters(result, start, stop, [(start + offset, kind) for offset, kind in fields],
                         slots, record.uniforms)
    except ValueError as exc:
        raise ValueError(f'{name!r}: {exc}') from exc


# Families where order or a uniform buffer index hides a field. Offsets follow the
# shipped Serialize methods. Unlisted fields still go through remap_parameters.
_FIELDS = {
    b'TFilterCS': ((12, _UAV), (16, _SAMPLER)),
    b'FLUTBlenderCS': ((4, _UAV),),
    b'FPostProcessMotionBlurCS': ((4, _UAV),),
    b'FPostProcessTemporalAACS': ((30, _SAMPLER), (218, _SRV)),
    b'FPostProcessTonemapCS': _texture_pairs(26, 46, 246) + ((186, _SRV), (326, _SRV)),
    b'FPostProcessSubsurfaceSetupPS': ((0, _SAMPLER), (198, _SRV)) + _texture_pairs(26, 186),
    b'FPostProcessSubsurfaceVisualizePS': _texture_pairs(186),
    b'TPostProcessSubsurfacePS': _texture_pairs(26),
    b'FPostProcessVisualizeShadingModelsPS': _texture_pairs(26),
    b'FPostProcessVisualizeBufferPS': _texture_pairs(26, 312),
    b'FPostProcessLpvDirectionalOcclusionPS': _texture_pairs(24),
    b'TStandardDeferredReflectionPS': _texture_pairs(68),
    b'FPlanarReflectionPS': _texture_pairs(88),
    b'FIgnitionMipmap2dPS': _texture_pairs(0),
    b'FIgnitionMipmap3dPS': _texture_pairs(0),
    b'FTiledDeferredLightingCS': ((32, _SRV), (126, _SRV)),
    b'TCapsuleShadowingCS': _texture_pairs(96, 286) + ((4, _UAV), (12, _UAV), (26, _UAV), (234, _SRV)),
    b'TDistanceFieldShadowingCS': _texture_pairs(116),
    b'TVolumetricFogLightScatteringCS': ((4, _SRV), (8, _SAMPLER), (90, _SRV), (94, _SRV), (102, _SRV),
                                         (172, _SAMPLER), (258, _SAMPLER), (328, _SRV), (332, _SAMPLER)),
    b'FRayTracedShadowHeightfieldsPS': ((22, _SAMPLER),),
    b'FRecomputeTangentsPerTrianglePassCS': ((0, _UAV),),
    b'TVisualizeMeshDistanceFieldCS': ((4, _UAV),),
    b'FBuildTileConesCS': ((180, _UAV),),
    b'FCombineIrradianceScreenGridCS': ((4, _UAV),),
    b'FCompositeHeightfieldsIntoGlobalDistanceFieldCS': ((66, _UAV),),
    b'FSampleTrianglesCS': ((4, _UAV),),
    b'FCopyObjectBufferCS': ((4, _UAV), (12, _UAV)),
    b'FCopySurfelBufferCS': ((4, _UAV), (12, _UAV)),
    b'FCopyVPLFluxBufferCS': ((4, _UAV),),
    b'FSetupLightVPLsIndirectArgumentsCS': ((4, _UAV),),
    b'FSetupVPLCullndirectArgumentsCS': ((4, _UAV),),
    b'FVPLPlacementCS': ((4, _UAV), (12, _UAV)),
    b'TRemoveObjectsFromBufferCS': ((22, _UAV),),
    b'FLpvBuildGeometryVolumeCS': ((80, _UAV), (88, _UAV)),
    b'FLpvInject_GenerateVplListsCS': ((64, _UAV), (72, _UAV)),
}


def retarget_cache(data: bytes, sizes: dict[bytes, int], bindings: dict) -> bytes:
    """Retarget shared PCD3D_SM5 records to Vulkan using uncompressed resource sizes."""
    result = bytearray(data)
    for record in _records(data):
        if record.code or _INT.unpack_from(data, record.shader_platform)[0] != _PCD3D_SM5:
            raise ValueError('Retargeting requires shared PCD3D_SM5 resources')
        size = sizes.get(record.key)
        if type(size) is not int or not 0 < size < 1 << 31:
            raise ValueError(f'Missing or invalid Vulkan size for {record.key.hex()}')
        _INT.pack_into(result, record.shader_platform, _VULKAN_SM5)
        _INT.pack_into(result, record.resource_platform, _VULKAN_SM5)
        _INT.pack_into(result, record.size_offset, size)
        _remap_resources(result, record, bindings[record.key])
    return bytes(result)
