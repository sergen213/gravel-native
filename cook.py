"""Cook a private Vulkan shader overlay from an installed copy of Gravel."""
import argparse
import os
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

from global_cache import parse_cache, retarget_cache
from library import BASE, material_batches
from shaders import (
    ARCHIVE,
    GLOBAL,
    PAKS,
    RECORD,
    U32,
    load_archive,
    read_pak,
    split_shader,
)

BUILD = Path(__file__).resolve().parent / 'build'
PATCH = PAKS / 'pakchunk0-WindowsNoEditor_0_P.pak'
PAIR = struct.Struct('<II')
BINDING = struct.Struct('<IIIII')
# PE 0xc99270 derives byte 5 (type index) in memory; it isn't serialized.
_COPY = struct.Struct('<HBBBHH')


def array(data):
    return U32.pack(len(data)) + data


def interface_mask(dx, stage):
    # Vertex attributes and fragment targets are the only fixed pipeline endpoints.
    if stage not in (0, 3):
        return 0
    signature = b'ISGN' if stage == 0 else b'OSGN'
    for i in range(U32.unpack_from(dx, 28)[0]):
        pos = U32.unpack_from(dx, 32 + 4 * i)[0]
        if dx[pos:pos + 4] != signature:
            continue
        mask = 0
        count, = U32.unpack_from(dx, pos + 8)
        for j in range(count):
            name, index, system = struct.unpack_from('<3I', dx, pos + 16 + j * 24)
            begin = pos + 8 + name
            semantic = dx[begin:dx.index(b'\0', begin)].upper()
            if stage == 0 and system == 0:
                if semantic != b'ATTRIBUTE' or index >= 16:
                    raise ValueError('Unsupported vertex attribute')
                mask |= 1 << index
            if stage == 3 and semantic == b'SV_TARGET' and index < 8:
                mask |= 1 << index
            if stage == 3 and semantic.startswith(b'SV_DEPTH'):
                mask |= 0x8000
        return mask
    raise ValueError(f'Missing {signature!r} signature')


def constant_buffers(dx, count):
    # SM5 dcl_constantbuffer cbN[M] declares M vectors of four 32-bit components.
    sizes = {}
    if not count:
        return sizes
    for i in range(U32.unpack_from(dx, 28)[0]):
        pos = U32.unpack_from(dx, 32 + 4 * i)[0]
        if dx[pos:pos + 4] not in (b'SHEX', b'SHDR'):
            continue
        end = pos + 8 + U32.unpack_from(dx, pos + 4)[0]
        pos += 16
        while pos < end:
            token, = U32.unpack_from(dx, pos)
            op = token & 0x7ff
            words = U32.unpack_from(dx, pos + 4)[0] if op == 53 else token >> 24 & 127
            if not words or pos + words * 4 > end:
                raise ValueError('Invalid SM5 instruction size')
            if op == 89 and words == 4:
                slot, vectors = PAIR.unpack_from(dx, pos + 8)
                if slot in sizes or slot >= 14 or not 0 < vectors <= 4096:
                    raise ValueError('Invalid SM5 constant buffer')
                sizes[slot] = vectors * 16
                if len(sizes) == count:
                    return sizes
            pos += words * 4
    raise ValueError('Missing SM5 constant buffer')


def uniform_program(dx, bindings, has_globals):
    # UE writes loose parameters to packed slot zero. Named uniforms instead
    # execute a word-copy range indexed by the original bN, including gaps.
    buffers = [(row[1], binding) for binding, row in enumerate(bindings) if row[0] == 2]
    sizes = constant_buffers(dx, len(buffers))
    if has_globals and (not buffers or buffers[0][0] != 0):
        raise ValueError('Missing loose parameter buffer')
    pairs = bytearray()
    packed = bytearray()
    ranges = [0] * (max(sizes) + 1) if len(buffers) > has_globals else []
    copies = bytearray()
    for index, (reg, binding) in enumerate(buffers):
        pairs.extend((0, binding))
        packed += U32.pack(sizes[reg])
        if reg or not has_globals:
            ranges[reg] = (len(copies) // _COPY.size << 16) | 1
            copies += _COPY.pack(0, reg, index, ord('h'), 0, sizes[reg] // 4)
    return (U32.pack(len(buffers)) + pairs + PAIR.pack(0, len(buffers)) + packed
            + struct.pack(f'<I{len(ranges)}I', len(ranges), *ranges)
            + U32.pack(len(copies) // _COPY.size) + copies)


def graphics_pairs(first, textures, samplers, layouts):
    # PE+0xcb4050 walks both arrays using the texture count. Repeating the last
    # exact write keeps every independent descriptor and its resource intact.
    paired = [[0] * first, [0] * first]
    for slot in range(first):
        groups = []
        for stream in (textures, samplers):
            start = stream[slot]
            end = start
            if start:
                while end < len(stream) and stream[end] >> 24 == slot:
                    end += 1
                if start < first or start == end:
                    raise ValueError('Invalid uniform resource offset')
            groups.append(stream[start:end])
        tex, samp = groups
        if not tex and not samp:
            continue
        if not samp and layouts[slot] == 0x0af80af0 and len(tex) == 1 and (tex[0] >> 8 & 0xffff) == 18:
            # Directional shadow Load uses no sampler. This UB's resource 1 is
            # a sampler; bind it only to the unused sampler half of the image.
            groups[1] = ((slot << 24) | (1 << 8) | (tex[0] & 255),)
        length = max(len(tex), len(samp))
        for dest, group in zip(paired, groups):
            if not group:
                raise ValueError('Missing uniform resource partner')
            dest[slot] = len(dest)
            dest.extend(group)
            dest.extend([group[-1]] * (length - len(group)))
    return tuple((*stream, 0xffffffff) for stream in paired)


def uniform_registers(table):
    """D3D registers filled from uniform buffers, as (kind, register)."""
    first = U32.unpack_from(table)[0].bit_length()
    owned = set()
    pos = 4
    for kind in (0, 3, 1, None, 0):
        count, = U32.unpack_from(table, pos)
        end = pos + 4 + count * 4
        if kind is not None:
            owned.update((kind, table[i]) for i in range(pos + 4 + first * 4, end - 4, 4))
        pos = end
    return owned


def resource_table(table, slots, stage):
    bits, = U32.unpack_from(table)
    first = bits.bit_length()
    if not bits:
        if len(table) != 24:
            raise ValueError('Unexpected resources with an empty uniform mask')
        return PAIR.pack(0, 0xffffffff) + table[4:]
    # D3D appends TextureMap to its base table. Vulkan stores it first.
    streams = []
    pos = 4
    for kind in (0, 3, 1, None, 0):
        count, = U32.unpack_from(table, pos)
        end = pos + 4 + count * 4
        stream = bytearray(table[pos:end])
        if kind is not None:
            if count <= first or U32.unpack_from(stream, -4)[0] != 0xffffffff:
                raise ValueError('Missing resource table terminator')
            for i in range(4 + first * 4, len(stream) - 4, 4):
                # High 24 bits retain the UB slot and resource index.
                binding = slots.get((kind, stream[i]))
                if binding is None or binding > 255 or not bits & (1 << stream[i + 3]):
                    raise ValueError('Invalid uniform resource token')
                stream[i] = binding
        streams.append(stream)
        pos = end
    # Compute checks the sampler count separately (PE+0xcafcc6).
    if stage != 5:
        tex, samp, layouts = (memoryview(streams[i])[4:].cast('I') for i in (4, 1, 3))
        for i, words in zip((4, 1), graphics_pairs(first, tex, samp, layouts)):
            streams[i] = struct.pack(f'<I{len(words)}I', len(words), *words)
    return PAIR.pack(bits, first - 1) + streams[4] + b''.join(streams[:4])


def shader_blob(key, stage, source, bindings, slots, spirv):
    table, dx, optional = source
    if spirv[:4] != b'\x03\x02\x23\x07' or len(spirv) % 4:
        raise ValueError('Invalid compiler output')
    # FVulkanCodeHeader at PE+0xc97b40.
    has_globals, samplers, _, uniforms, uavs = optional[5:10]
    descriptors = [row[4] for row in bindings]
    image_count = sum(t <= 3 for t in descriptors)
    buffer_count = sum(6 <= t <= 8 for t in descriptors)
    header = bytearray(PAIR.pack(0, 0))
    header += resource_table(table, slots, stage)
    header += struct.pack('<HBBBI', interface_mask(dx, stage), samplers, uniforms, uavs, len(descriptors))
    header += struct.pack(f'<{len(descriptors)}I', *descriptors)
    header += struct.pack('<HH', image_count, buffer_count)
    header += uniform_program(dx, bindings, has_globals)
    label = key.hex().encode('ascii') + b'\0'
    header += array(label) + key
    return bytes(header) + array(label) + array(spirv) + array(b'') + optional


def compile_modules(records):
    """Batch DXBC by descriptor set, without assuming a UE shader header."""
    request = bytearray()
    total = 0
    for descriptor_set, dx in records:
        request += PAIR.pack(len(dx), descriptor_set)
        request += dx
        total += 1
    result = subprocess.run([BUILD / 'compile'], input=request, stdout=subprocess.PIPE, check=True)
    data = result.stdout
    pos = 0
    for _ in range(total):
        if pos + PAIR.size > len(data):
            raise ValueError('Missing compiler output')
        size, count = PAIR.unpack_from(data, pos)
        pos += PAIR.size
        end = pos + count * BINDING.size
        if end + size > len(data):
            raise ValueError('Truncated compiler output')
        yield list(BINDING.iter_unpack(memoryview(data)[pos:end])), data[end:end + size]
        pos = end + size
    if pos != len(data):
        raise ValueError('Unexpected extra compiler output')


def convert(sources):
    """Yield key, stage, blob and the bindings that shader parameters must address directly."""
    records = ((0 if stage == 5 else stage, dx) for stage, (_, dx, _) in sources.values())
    for (key, (stage, source)), (bindings, spirv) in zip(sources.items(), compile_modules(records), strict=True):
        slots = {}
        for i, row in enumerate(bindings):
            # Counter descriptors follow their UAV and share its register.
            slots.setdefault(row[:2], i)
        try:
            blob = shader_blob(key, stage, source, bindings, slots, spirv)
        except ValueError as exc:
            raise ValueError(f'Shader {key.hex()}: {exc}') from exc
        owned = uniform_registers(source[0])
        yield key, stage, blob, {reg: slot for reg, slot in slots.items() if reg[0] != 2 and reg not in owned}


def cook(output, *, materials=False, progress=lambda share: None):
    """Write the overlay. progress gets 0 to 1 in proportion to time with materials: 45% shaders, then packages."""
    if materials:
        from material_pak import write_material_pak
        from menu_fx import write_menu_pak
        from menu_options import write_options_pak

    output = output.absolute()
    if os.path.lexists(output):
        raise FileExistsError(f'Refusing to overwrite {output}')
    cache = bytes(read_pak(PATCH, GLOBAL))
    archive = read_pak(PATCH, ARCHIVE)
    entries = load_archive(archive)
    records = parse_cache(cache)
    sources = {}
    for stage, key, inline in records:
        if inline or key not in entries or entries[key][0] != stage:
            raise ValueError(f'Unexpected shader resource {key.hex()}')
        if key not in sources:
            sources[key] = stage, split_shader(archive, entries[key])

    sizes = {}
    bindings = {}
    count = len(sources)
    if materials:
        base = read_pak(BASE, ARCHIVE)
        base_entries = load_archive(base)
        count = len(entries.keys() | base_entries.keys())

    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / 'overlay'
        dest = root / ARCHIVE.replace('PCD3D_SM5', 'SF_VULKAN_SM5')
        dest.parent.mkdir(parents=True)
        index = bytearray(U32.pack(count))
        with dest.open('xb') as stream:
            start = 4 + count * RECORD.size
            stream.seek(start)

            def append(batch):
                for key, stage, blob, slots in convert(batch):
                    bindings[key] = slots
                    packed = zlib.compress(blob, 1)
                    if len(packed) >= len(blob):
                        packed = blob
                    index.extend(RECORD.pack(key, stream.tell() - start, len(packed), len(blob), stage))
                    sizes[key] = len(blob)
                    stream.write(packed)
                progress(0.45 * len(sizes) / count)

            append(sources)
            if materials:
                for data, lookup in ((archive, entries), (base, base_entries)):
                    for batch in material_batches(data, lookup, sizes):
                        append(batch)
                del data, base
            if len(sizes) != count or len(index) != start:
                raise ValueError('Shader archive count mismatch')
            stream.seek(0)
            stream.write(index)
        del archive
        converted = retarget_cache(cache, sizes, bindings)
        if parse_cache(converted) != records:
            raise ValueError('Global map identities changed')
        dest = root / GLOBAL.replace('PCD3D_SM5', 'SF_VULKAN_SM5')
        dest.parent.mkdir(parents=True)
        dest.write_bytes(converted)
        if materials:
            base_entries.update(entries)
            path = root / 'gravel/Content/Paks/pakchunk0-WindowsNoEditor_1_P.pak'
            path.parent.mkdir()
            packages = write_material_pak(path, base_entries, sizes, bindings,
                                          progress=lambda share: progress(0.45 + 0.55 * share))
            print(f'{packages} material packages')
            write_menu_pak(path.parent)
            write_options_pak(path.parent)
        os.rename(root, output)
    print(f'{len(records)} global records, {len(sizes)} validated SPIR-V modules: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='new private overlay directory, not the game root')
    parser.add_argument('--materials', action='store_true', help='also cook material shaders and package overrides')
    args = parser.parse_args()
    cook(args.output, materials=args.materials)
