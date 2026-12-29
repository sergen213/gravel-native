"""Inspect and retarget shared shader records in Gravel's monolithic UE 4.17 packages."""
from struct import Struct, error
from typing import NamedTuple

from global_cache import (
    _BINDING,
    _INT,
    _PCD3D_SM5,
    _RESOURCE,
    _VULKAN_SM5,
    _name,
    _texture_pairs,
    remap_parameters,
)

_SUMMARY = Struct('<4xii8x5i')
_EXPORT = Struct('<i24xqq')
_FNAME = Struct('<Q')  # index plus zero instance number
_IDENTITY = Struct('<20sQQ20xQ20sIIi')  # map, pipeline, VF, VF hash, type, source, target, uniforms
_MATERIALS = (b'Material', b'MaterialInstanceConstant', b'LandscapeMaterialInstanceConstant')
_PREFIX = b'Compiling '
_FIELD = b': Platform='
_SOURCE = b'PCD3D_SM5, Usage='
_TARGET = b'SF_VULKAN_SM5, Usage='


class MaterialShader(NamedTuple):
    stage: int
    key: bytes
    shader_platform: int
    resource_platform: int
    size_offset: int
    resources: tuple[tuple[int, int], ...]  # byte offset, register kind
    parameters: tuple[int, int]  # byte range before the shader identity
    uniforms: tuple[int, ...]


class MaterialMap(NamedTuple):
    map_platform: int
    platform_offset: int
    label_end: int
    shaders: list[MaterialShader]


def _string_end(data, pos, limit):
    length, = _INT.unpack_from(data, pos)
    end = pos + 4 + max(length, -2 * length)
    if end > limit or (length and data[end - 1]):
        raise ValueError(f'Invalid package string at {pos:#x}')
    return end


# Serialized byte count, texture/sampler pair offsets, standalone SRV offsets.
_FACTORY_FIELDS = {
    (b'FParticleSpriteVertexFactory', 0): (10, (), (6,)),
    (b'FGPUSpriteVertexFactory', 0): (42, (10, 18, 26, 34), (0,)),
}
# Only FVelocityVS binds the previous-frame buffers in these layouts.
_VELOCITY_FIELDS = {name: (76, (), (72,)) for name in (b'FMeshParticleVertexFactory', b'FNiagaraMeshVertexFactory')}
for _suffix in (b'true', b'false'):
    for _skin in (b'TGPUSkinVertexFactory', b'TGPUSkinMorphVertexFactory'):
        _FACTORY_FIELDS[_skin + _suffix, 0] = (26, (), (18,))
        _VELOCITY_FIELDS[_skin + _suffix] = (26, (), (18, 22))
    _FACTORY_FIELDS[b'TGPUSkinAPEXClothVertexFactory' + _suffix, 0] = (40, (), (18, 26))
    _VELOCITY_FIELDS[b'TGPUSkinAPEXClothVertexFactory' + _suffix] = (40, (), (18, 22, 26, 30))
for _landscape in (b'FLandscapeVertexFactory', b'FLandscapeXYOffsetVertexFactory'):
    _FACTORY_FIELDS[_landscape, 0] = (40, (0, 32), ())
    _FACTORY_FIELDS[_landscape, 3] = (14, (0,), ())
_FACTORIES = {name for name, _ in _FACTORY_FIELDS} | _VELOCITY_FIELDS.keys()


_SCENE_PIXEL = (b'FBatchedDeferredDecalPS', b'FDeferredDecalPS', b'TDistortionMeshPS<FDistortMeshAccumulatePolicy>',
                b'FVelocityPS', b'FFPostProcessMaterialPS_HighEnd')


def _scene(data, start, limit):
    # A variable array of six-byte uniforms precedes the scene textures.
    count, = _INT.unpack_from(data, start + 6)
    pos = start + 30 + count * 6
    if count < 0 or pos + 8 > limit:
        raise ValueError('Invalid scene texture parameters')
    return pos


def _exports(data):
    if data[:8] != b'\xc1\x83\x2a\x9e\xf9\xff\xff\xff':
        raise ValueError('Expected a Gravel cooked package')
    versions, = _INT.unpack_from(data, 20)
    pos = 24 + 20 * versions
    if versions < 0 or pos + 8 > len(data):
        raise ValueError('Invalid package version table')
    total, = _INT.unpack_from(data, pos)
    pos = _string_end(data, pos + 4, len(data))
    count, names, ne, exports, ni, imports, depends = _SUMMARY.unpack_from(data, pos)
    if (min(count, ne, ni) < 0 or not pos + _SUMMARY.size <= names <= imports <= total <= len(data)
            or imports + 28 * ni != exports or exports + 104 * ne != depends or depends > total):
        raise ValueError('Unsupported package tables or split exports')
    classes = set()
    resource_types = {}
    none = None
    for index in range(count):
        end = _string_end(data, names, imports - 4)
        name = data[names + 4:end - 1]
        if name in _MATERIALS:
            classes.add(index)
        elif (name.startswith((b'TTranslucentLightingInjectPSLightType_', b'TBasePassVS', b'TBasePassPS',
                               b'TLightMapDensityPS', b'TSlateMaterialShaderPS'))
              or name in _SCENE_PIXEL
              or name in (b'FLightFunctionPS', b'FLightHeightfieldsPS', b'FEvaluateSurfelMaterialCS', b'FVelocityVS')
              or (name.startswith(b'TShadowDepthPS') and name.endswith(b'true'))
              or bytes(name) in _FACTORIES):
            resource_types[index] = bytes(name)
        elif name == b'None':
            none = index
        names = end + 4  # two name hashes
    for pos in range(exports, depends, 104):
        cls, size, start = _EXPORT.unpack_from(data, pos)
        if cls >= 0:
            continue
        if -cls > ni:
            raise ValueError('Invalid export class import')
        name, = _FNAME.unpack_from(data, imports + 28 * (-cls - 1) + 20)
        if name in classes:
            if none is None or size < 0 or not total <= start <= start + size <= len(data):
                raise ValueError('Invalid material export')
            yield start, start + size, none, count, resource_types


def _shader(data, start, end, entries, pipeline, factory, kind, none, resource_types):
    resource = end - _RESOURCE.size
    if resource < start + 20 + _IDENTITY.size + 8:
        raise ValueError(f'Truncated shader at {start:#x}')
    stage, platform, key, instructions, samplers, size, shared = _RESOURCE.unpack_from(data, resource)
    entry = entries.get(key)
    if (not entry or stage > 5 or platform != _PCD3D_SM5 or shared != 1 or min(instructions, samplers) < 0
            or size <= 0 or (stage, size) != (entry[0], entry[3])):
        raise ValueError(f'Invalid shared resource {key.hex()} at {resource:#x}')

    # Type-specific parameters have no general length. The output key repeats
    # immediately before the shader identity and must lead exactly to the resource.
    anchor = data.find(key, start, resource)
    pos = anchor + 20 + _IDENTITY.size
    if anchor < 0 or pos > resource - 8 or data.find(key, anchor + 1, resource) >= 0:
        raise ValueError(f'Missing or ambiguous shader identity at {start:#x}')
    map_id, pipe, vf, name, source, freq, target, uniforms = _IDENTITY.unpack_from(data, anchor + 20)
    if ((pipe, vf, name, freq, target) != (pipeline, factory, kind, stage, platform)
            or uniforms < 0 or not any(map_id) or not any(source)):
        raise ValueError(f'Invalid shader identity at {anchor:#x}')
    shader_platform = pos - 8
    indices = []
    for _ in range(uniforms):
        _, pos = _name(data, pos, resource - 8 - _BINDING.size)
        index, bound = _BINDING.unpack_from(data, pos)
        if index == 0xffff or bound != 1:
            raise ValueError(f'Invalid uniform binding at {pos:#x}')
        indices.append(index)
        pos += _BINDING.size
    if pos != resource - 8 or _FNAME.unpack_from(data, pos)[0] not in (none, kind):
        raise ValueError(f'Invalid resource type at {pos:#x}')
    pairs = ()
    resources = ()
    srv, uav, sampler = 0, 1, 3
    factory_type = resource_types.get(factory)
    fields = _FACTORY_FIELDS.get((factory_type, stage)) if factory_type else None
    resource_type = resource_types.get(kind)
    if resource_type == b'FVelocityVS':
        if stage != 0:
            raise ValueError('Invalid velocity vertex shader stage')
        fields = _VELOCITY_FIELDS.get(factory_type, fields)
    elif resource_type == b'FEvaluateSurfelMaterialCS':
        if stage != 5:
            raise ValueError('Invalid surfel shader stage')
        scene = _scene(data, start, anchor - 42 - 126)
        pairs = (scene, scene + 126)
        resources = ((anchor - 42, srv), (anchor - 30, uav))
    elif resource_type:
        if resource_type.startswith(b'TBasePassVS'):
            if stage != 0 or anchor - start < 180:
                raise ValueError('Invalid base pass vertex parameters')
            pairs = (anchor - 180, anchor - 142, anchor - 134, anchor - 126)
        elif stage != 3 or anchor - start < 90:
            raise ValueError('Invalid pixel shader parameters')
        elif resource_type.startswith(b'TBasePassPS'):
            shadowed = resource_type.startswith(b'TBasePassPSFSelfShadowedTranslucencyPolicy')
            scene = _scene(data, start, anchor - (390 if shadowed else 290) - 126)
            pairs = (scene, scene + 114, scene + 126, anchor - 282, anchor - 250,
                     *range(anchor - 222, anchor - 182, 8), anchor - 176, anchor - 86)
            if shadowed:
                pairs += (anchor - 390, anchor - 382)
            resources = tuple((anchor - dist, srv) for dist in (290, 72, 68, 60))
        elif resource_type == b'FLightHeightfieldsPS':
            pairs = (anchor - 20,)
            resources = tuple((anchor - dist, srv) for dist in (64, 54, 50, 46)) + ((anchor - 42, sampler),)
        elif resource_type.startswith(b'TShadowDepthPS'):
            resources = tuple((anchor - dist, uav) for dist in (32, 24, 16, 8))  # reflective shadow maps
        elif resource_type.startswith(b'TSlateMaterialShaderPS'):
            # PE 0x140ebd590 writes the element sampler before its texture.
            resources = ((anchor - 8, sampler), (anchor - 4, srv))
        elif resource_type.startswith(b'TLightMapDensityPS'):
            pairs = (anchor - 8,)
        elif resource_type == b'FFPostProcessMaterialPS_HighEnd':
            scene = _scene(data, start, anchor - 166 - 106)
            pairs = (scene, scene + 106, anchor - 140)
            resources = ((anchor - 166, sampler),)
        elif resource_type == b'FVelocityPS':
            scene = _scene(data, start, anchor - 114)
            pairs = (scene, scene + 114)
        elif resource_type in _SCENE_PIXEL:
            pairs = (_scene(data, start, anchor),)
        elif resource_type == b'FLightFunctionPS':
            tail = anchor - 126
            head = _scene(data, start, tail)
            if data[head:head + 8] != data[tail:tail + 8]:
                raise ValueError('Inconsistent light function texture bindings')
            pairs = (head, tail)
        else:
            pairs = (anchor - 90, anchor - 82, anchor - 56)
    if fields:
        # The factory header repeats the identity's FName and source hash
        # with the shader frequency inserted between them.
        marker = data[anchor + 48:anchor + 56] + bytes((stage,)) + data[anchor + 56:anchor + 76]
        header = data.rfind(marker, start, anchor)
        payload = header + len(marker) + 4
        length, textures, buffers = fields
        if (header < start or payload + length > anchor
                or _INT.unpack_from(data, payload - 4)[0] != payload + length):
            raise ValueError(f'Invalid vertex factory parameters for {factory_type!r} at {start:#x}')
        pairs += tuple(payload + offset for offset in textures)
        resources += tuple((payload + offset, srv) for offset in buffers)
    if pairs:
        resources += _texture_pairs(*pairs)
    return MaterialShader(stage, key, shader_platform, resource + 4, end - 8, resources,
                          (start, anchor), tuple(indices))


def _groups(data, pos, stop, entries, none, names, resource_types):
    shaders = []

    def count():
        nonlocal pos
        value, = _INT.unpack_from(data, pos)
        pos += 4
        if not 0 <= value <= (stop - pos) // 8:
            raise ValueError(f'Invalid shader array at {pos - 4:#x}')
        return value

    def name():
        nonlocal pos
        index, = _FNAME.unpack_from(data, pos)
        pos += 8
        if index >= names or index == none or pos > stop:
            raise ValueError(f'Invalid shader name at {pos - 8:#x}')
        return index

    def array(factory, pipeline):
        nonlocal pos
        for _ in range(count()):
            kind = name()
            end, = _INT.unpack_from(data, pos)
            if end > stop:
                raise ValueError(f'Shader exceeds export at {pos:#x}')
            shaders.append(_shader(data, pos + 4, end, entries, pipeline, factory, kind, none, resource_types))
            pos = end

    def group(factory):
        array(factory, none)
        for _ in range(count()):
            array(factory, name())

    group(none)
    for _ in range(count()):
        group(name())
    return pos, shaders


def scan_materials(data: bytes, entries: dict) -> list[MaterialMap]:
    """Return verified package-relative field offsets using shaders.load_archive entries."""
    maps = []
    try:
        for start, stop, none, names, resource_types in _exports(data):
            first = len(maps)
            pos = start
            while (label := data.find(_PREFIX, pos, stop)) >= 0:
                if label < pos + 4:
                    raise ValueError('Missing material label length')
                end = _string_end(data, label - 4, stop)
                field = data.find(_FIELD, label, end)
                platform = field + len(_FIELD)
                if (field < 0 or not data.startswith(_SOURCE, platform, end)
                        or data.find(b'\0', label, end) != end - 1):
                    raise ValueError(f'Unsupported material platform at {label:#x}')
                # PE 0x14167171c reads the map target immediately before its
                # friendly-name FString. The diagnostic repeats that exact name.
                name = data[label + len(_PREFIX):field] + b'\0'
                marker = _INT.pack(len(name)) + name
                friendly = data.find(marker, pos, label - 4)
                if (not name[:-1] or friendly < pos + 4
                        or data.find(marker, friendly + 1, label - 4) >= 0
                        or _INT.unpack_from(data, friendly - 4)[0] != _PCD3D_SM5):
                    raise ValueError(f'Missing or ambiguous material map target at {label:#x}')
                pos, shaders = _groups(data, end, stop, entries, none, names, resource_types)
                maps.append(MaterialMap(friendly - 4, platform, end, shaders))
            if (pos != start and pos != stop) or data.count(b'Platform=', start, stop) != len(maps) - first:
                raise ValueError(f'Incomplete material map at {pos:#x}')
    except error as exc:
        raise ValueError('Truncated package') from exc
    return maps


def retarget_materials(data: bytes, entries: dict, sizes: dict[bytes, int], bindings: dict) -> bytes:
    """Patch a package copy; sizes are uncompressed Vulkan blob lengths by original key."""
    maps = scan_materials(data, entries)
    if not maps:
        return data
    result = bytearray(data)
    for material in maps:
        # Recover four spaces from the diagnostic Usage list without relocating
        # any FString, absolute shader end, export or bulk-data offset.
        start, end = material.platform_offset, material.label_end
        suffix = data[start + len(_SOURCE):end]
        label = _TARGET + suffix.replace(b', ', b',', len(_TARGET) - len(_SOURCE))
        if len(label) != end - start:
            raise ValueError(f'Insufficient material label space at {start:#x}')
        result[start:end] = label
        _INT.pack_into(result, material.map_platform, _VULKAN_SM5)
        for record in material.shaders:
            size = sizes.get(record.key)
            if type(size) is not int or not 0 < size < 1 << 31:
                raise ValueError(f'Missing or invalid converted size for {record.key.hex()}')
            try:
                remap_parameters(result, *record.parameters, record.resources, bindings[record.key], record.uniforms)
            except ValueError as exc:
                raise ValueError(f'{record.key.hex()}: {exc}') from exc
            _INT.pack_into(result, record.shader_platform, _VULKAN_SM5)
            _INT.pack_into(result, record.resource_platform, _VULKAN_SM5)
            _INT.pack_into(result, record.size_offset, size)
    return bytes(result)
