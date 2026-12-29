"""Read Gravel's FX11 pass assignments and shader reflection without extracting assets."""
import struct
from typing import NamedTuple


class ConstantType(NamedTuple):
    name: str
    rows: int
    columns: int
    elements: int  # zero for a non-array
    stride: int
    packed_size: int
    column_major: bool


# SBinaryConstant components: EScalarType and raw 32-bit payload (including float bits).
_Values = tuple[tuple[int, int], ...]


class Binding(NamedTuple):
    kind: int
    slot: int
    return_type: int
    dimension: int
    stride: int | None
    flags: int


class Effect(NamedTuple):
    passes: list[tuple[str, str, dict[int, int]]]  # technique, pass, DXBC stage -> file offset
    groups: list[str]  # group per pass; technique names can repeat across groups
    bindings: dict[int, dict[str, Binding]]  # DXBC offset -> name -> RDEF resource
    constants: dict[str, dict[str, tuple[int, int]]]  # buffer -> field -> byte offset, size
    declarations: dict[str, tuple[str, int | None]]  # FX type, explicit register (if any)
    constant_sizes: dict[str, int]  # declared buffer bytes, including trailing padding
    constant_types: dict[str, dict[str, ConstantType]]
    states: dict[str, dict[tuple[int, int], _Values]]  # object -> (state ID, index) -> values
    pass_states: list[dict[int, str | _Values]]  # per pass: state ID -> object name or values


# Microsoft FX11 Binary/EffectBinaryFormat.h (SBinaryHeader5, EObjectType) and
# Binary/EffectStates11.h (g_lvGeneral). Only the installed effect profile is supported.
_HEADER = struct.Struct('<24I')
_STAGE = {6: 1, 7: 0, 58: 5}
_RESOURCE = {10: 2, 12: 2, 13: 2, 14: 2, 16: 2, 17: 2, 23: 2, 21: 3,
             31: 4, 33: 4, 34: 4, 35: 4, 39: 5, 40: 6}
# g_lvGeneral ranges by EObjectType; sampler Texture assignments aren't in this profile.
_OBJECT_STATES = {4: range(12, 22), 3: range(22, 36), 2: range(36, 45), 21: range(45, 55)}
_PASS_OBJECT = {0: 4, 1: 3, 2: 2}
_BOOL = (14, 18, 19, 20, 21, 22, 25, 36, 37)
# Integer domains of FX11 state enums and masks (D3D11_BLEND skips 12 and 13).
_DOMAINS = {
    **dict.fromkeys(_BOOL, range(2)),
    12: (2, 3), 13: range(1, 4), 23: range(2), 26: range(256), 27: range(256),
    **dict.fromkeys((24, *range(28, 36), 51), range(1, 9)),
    **dict.fromkeys((38, 39, 41, 42), (*range(1, 12), *range(14, 20))),
    **dict.fromkeys((40, 43, 46, 47, 48), range(1, 6)),
    44: range(16), 50: range(1, 17),
    45: {mode | op for mode in (0, 0x80) for op in (0, 1, 4, 5, 16, 17, 20, 21, 85)},
}


def _name(data, start, end):
    stop = data.find(b'\0', start, end)
    if stop < 0:
        raise ValueError('Invalid FX11 or RDEF name offset')
    return data[start:stop].decode('ascii')


def _words(data, pos, count, end):
    if pos + count * 4 > end:
        raise ValueError('Truncated FX11 or DXBC record')
    return struct.unpack_from(f'<{count}I', data, pos)


def _reflect(data, start, end, stage, resources):
    """Validate an FX length-prefixed shader and read its own register assignments."""
    size, = _words(data, start - 4, 1, end)
    if start + size > end or data[start:start + 4] != b'DXBC':
        raise ValueError('Invalid FX11 shader reference')
    end = start + size
    length, chunks = _words(data, start + 24, 2, end)
    cursor = start + 32 + 4 * chunks
    if length != size or cursor > end:
        raise ValueError('Invalid DXBC size or chunk count')
    bindings = None
    instructions = False
    for i in range(chunks):
        offset, = _words(data, start + 32 + i * 4, 1, end)
        length, = _words(data, cursor + 4, 1, end)
        if start + offset != cursor or cursor + 8 + length > end:
            raise ValueError('Invalid DXBC chunk bounds')
        tag = data[cursor:cursor + 4]
        base = cursor + 8
        cursor = base + length
        if tag in (b'SHEX', b'SHDR'):
            version, = _words(data, base, 1, cursor)
            if instructions or version >> 16 != stage:
                raise ValueError('FX11 shader stage mismatch')
            instructions = True
        elif tag == b'RDEF':
            _, _, count, table, target = _words(data, base, 5, cursor)
            if (bindings is not None or target >> 16 != {0: 0xffff, 1: 0xfffe, 5: 0x4353}[stage]
                    or target & 0xffff not in (0x400, 0x500)):
                raise ValueError('Invalid RDEF shader target')
            bindings = {}
            for j in range(count):
                pos = base + table + 32 * j
                name, kind, result, dimension, samples, slot, elements, flags = _words(data, pos, 8, cursor)
                key = _name(data, base + name, cursor)
                if (key in bindings or elements != 1 or resources.get(key) not in
                        ((kind, slot), (kind, 0xffffffff))):
                    raise ValueError(f'Invalid RDEF binding for {key}')
                # Structured SRV/UAV declarations store byte stride in the sample-count word.
                stride = samples if kind in (5, 6) else None
                if stride is not None and (not stride or stride % 4 or dimension != 1):
                    raise ValueError(f'Invalid structured buffer layout for {key}')
                bindings[key] = Binding(kind, slot, result, dimension, stride, flags)
    if cursor != end or bindings is None or not instructions:
        raise ValueError('Incomplete DXBC shader')
    return bindings


def parse_effect(data: bytes) -> Effect:
    """Resolve named and inline FX11 shaders. All returned offsets point to DXBC magic."""
    if len(data) < _HEADER.size:
        raise ValueError('Missing FX11 header')
    h = _HEADER.unpack_from(data)
    limit = _HEADER.size + h[8]
    if (h[0] != 0xfeff2001 or any(h[4:7]) or h[9] or any(h[15:17]) or any(h[21:])
            or limit > len(data)):
        raise ValueError('Unsupported FX11 header')
    cursor = limit
    effect = Effect([], [], {}, {}, {}, {}, {}, {}, [])
    state_kinds = {}
    state_counts = dict.fromkeys((3, 2, 4, 21), 0)  # header order
    resources = {}
    named = {}

    def take(count):
        nonlocal cursor
        values = _words(data, cursor, count, len(data))
        cursor += count * 4
        return values

    def record(count):
        *values, annotations = take(count + 1)
        if annotations:
            raise ValueError('Unsupported FX11 annotations')
        return values

    def raw(offset, count):
        return _words(data, _HEADER.size + offset, count, limit)

    def string(offset):
        return _name(data, _HEADER.size + offset, limit)

    def declare(name, typename, slot):
        if not name or name in effect.declarations:
            raise ValueError(f'Invalid FX11 declaration: {name}')
        effect.declarations[name] = typename, None if slot == 0xffffffff else slot

    def values(state, kind, offset):
        count = 4 if state in (10, 52) else 1
        if kind != 1 or raw(offset, 1) != (count,):
            raise ValueError(f'Invalid FX11 initializer for state {state}')
        words = iter(raw(offset + 4, 2 * count))
        components = tuple(zip(words, words))
        for scalar, bits in components:
            if (scalar not in (1, 2, 3, 4) or (scalar == 4 and state not in _BOOL)
                    or (scalar == 1 and state not in (10, 16, 17, 49, 52, 53, 54))
                    or (state in _DOMAINS and bits not in _DOMAINS[state])):
                raise ValueError(f'Invalid FX11 constant for state {state}')
        return components

    def shader(offset, stage):
        start = _HEADER.size + offset + 4
        if start in effect.bindings:
            raise ValueError('Duplicate FX11 shader definition')
        effect.bindings[start] = _reflect(data, start, limit, stage, resources)
        return start

    variables = 0
    for _ in range(h[1]):
        name, size, flags, count, slot = record(5)
        buffer = string(name)
        declare(buffer, 'cbuffer', slot)
        if flags or not size or size % 16 or size > 65536:
            raise ValueError(f'Invalid FX11 constant buffer {buffer}')
        resources[buffer] = 0, slot
        effect.constant_sizes[buffer] = size
        fields = effect.constants[buffer] = {}
        types = effect.constant_types[buffer] = {}
        variables += count
        for _ in range(count):
            name, type_offset, _, pos, _, _ = record(6)
            field = string(name)
            type_name, category, elements, width, stride, packed, numeric = raw(type_offset, 7)
            typename = string(type_name)
            layout, scalar = numeric & 7, (numeric >> 3) & 31
            rows, columns = (numeric >> 8) & 7, (numeric >> 11) & 7
            column_major = bool(numeric & 0x4000)
            vectors, lanes = (columns, rows) if column_major else (rows, columns)
            length = elements or 1
            if (category != 1 or not field or not typename or pos + width > size or field in fields
                    or numeric >> 15 or scalar not in (1, 2, 3, 4) or layout not in (1, 2, 3)
                    or not 1 <= rows <= 4 or not 1 <= columns <= 4
                    or (layout != 3 and (rows != 1 or column_major)) or (layout == 1 and columns != 1)
                    or packed != rows * columns * length * 4 or stride != vectors * 16
                    or width != length * stride - (4 - lanes) * 4):
                raise ValueError(f'Invalid FX11 field {buffer}.{field}')
            fields[field] = pos, width
            types[field] = ConstantType(typename, rows, columns, elements, stride, packed, column_major)
    if variables != h[2]:
        raise ValueError('FX11 variable count mismatch')

    for _ in range(h[3]):
        name, type_offset, _, slot = take(4)
        key = string(name)
        typename, category, elements, _, _, _, kind = raw(type_offset, 7)
        if category != 2 or elements:
            raise ValueError('Unsupported FX11 object type or array')
        declare(key, string(typename), slot)
        if kind in _RESOURCE:
            resources[key] = _RESOURCE[kind], slot
        if kind in _OBJECT_STATES:
            state_kinds[key] = kind
            state_counts[kind] += 1
            states = effect.states[key] = {}
            assignments, = take(1)
            for _ in range(assignments):
                state, index, mode, value = take(4)
                if (state not in _OBJECT_STATES[kind] or (state, index) in states
                        or index >= (8 if 37 <= state <= 44 else 1)):
                    raise ValueError(f'Invalid FX11 assignment for {key}')
                states[state, index] = values(state, mode, value)
        elif kind in (5, 6):  # named PixelShader or VertexShader
            offset, = take(1)
            named[key] = kind - 5, offset
        elif kind not in _RESOURCE:
            raise ValueError(f'Unsupported FX11 object: {key}')
        record(0)

    if tuple(state_counts.values()) != h[11:15]:
        raise ValueError('FX11 state count mismatch')

    # A named shader can use resources declared later in the object table.
    for key, (stage, offset) in named.items():
        named[key] = stage, shader(offset, stage)

    techniques = 0
    for _ in range(h[19]):
        group_name, count = record(2)
        group = string(group_name)
        techniques += count
        for _ in range(count):
            technique_name, pass_count = record(2)
            technique = string(technique_name)
            for _ in range(pass_count):
                pass_name, assignments = record(2)
                stages = {}
                pass_states = {}
                for _ in range(assignments):
                    state, index, kind, value = take(4)
                    if index or state in pass_states:
                        raise ValueError('Invalid FX11 pass state assignment')
                    if state in _PASS_OBJECT:
                        ref = string(value) if kind == 2 else None
                        if state_kinds.get(ref) != _PASS_OBJECT[state]:
                            raise ValueError('Invalid FX11 state object reference')
                        pass_states[state] = ref
                        continue
                    if state in (9, 10, 11):
                        pass_states[state] = values(state, kind, value)
                        continue
                    if state == 8 and kind == 1 and raw(value, 3) == (1, 2, 0):
                        continue  # explicit null geometry shader
                    stage = _STAGE.get(state)
                    if stage is None or stage in stages:
                        raise ValueError('Unsupported FX11 shader assignment')
                    if kind == 2:
                        ref = named.get(string(value))
                        if ref is None or ref[0] != stage:
                            raise ValueError('Invalid FX11 named shader reference')
                        stages[stage] = ref[1]
                    elif kind == 7:
                        offset, stream_output = raw(value, 2)
                        if stream_output:
                            raise ValueError('Unsupported FX11 stream output')
                        stages[stage] = shader(offset, stage)
                    else:
                        raise ValueError('Unsupported FX11 shader initializer')
                if stages.keys() not in ({0, 1}, {5}):
                    raise ValueError('Incomplete FX11 pass')
                effect.groups.append(group)
                effect.pass_states.append(pass_states)
                effect.passes.append((technique, string(pass_name), stages))
    if (cursor != len(data) or techniques != h[7] or len(effect.bindings) != h[17]
            or h[17] - len(named) != h[18]):
        raise ValueError('FX11 table size or count mismatch')
    return effect
