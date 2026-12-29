"""Read Gravel's cooked UE 4.17 shader archives without exporting game files."""
import os
import struct
import zlib
from pathlib import Path

GAME = Path(os.environ.get('GRAVEL_GAME') or Path(__file__).resolve().parents[1]).resolve()
PAKS = GAME / 'gravel/Content/Paks'
GLOBAL = 'Engine/GlobalShaderCache-PCD3D_SM5.bin'
ARCHIVE = 'gravel/Content/ShaderArchive-PCD3D_SM5.ushaderbytecode'
RECORD = struct.Struct('<20sIIIB')
FOOTER = struct.Struct('<BIIQQ20s')
U32 = struct.Struct('<I')


def inflate(data, size):
    decoder = zlib.decompressobj()
    result = decoder.decompress(data, size + 1)
    if len(result) != size or not decoder.eof or decoder.unused_data:
        raise ValueError('Invalid compressed shader payload')
    return result


def read_pak(path, name):
    """Read a single named, unencrypted zlib entry in a version 4 PAK."""
    with path.open('rb') as pak:
        end = pak.seek(-FOOTER.size, 2)
        encrypted, magic, version, offset, size, _ = FOOTER.unpack(pak.read(FOOTER.size))
        if (encrypted, magic, version) != (0, 0x5A6F12E1, 4) or offset + size != end or size > 32 << 20:
            raise ValueError(f'Unsupported PAK index: {path}')
        pak.seek(offset)
        index = pak.read(size)
        target = name.encode('ascii') + b'\0'
        needle = U32.pack(len(target)) + target
        if index.count(needle) != 1:
            raise ValueError(f'Expected one {name} in {path}')
        entry = index.index(needle) + len(needle)
        pos, packed, raw, codec, blocks = struct.unpack_from('<QQQI20xI', index, entry)
        if codec != 1 or raw > 128 << 20 or not 0 < blocks <= 8192:
            raise ValueError(f'Unsupported compression for {name}')
        tail = entry + 52 + 16 * blocks
        flags, block_size = struct.unpack_from('<BI', index, tail)
        if flags or not block_size or (raw + block_size - 1) // block_size != blocks:
            raise ValueError(f'Invalid block layout for {name}')
        header_size = tail + 5 - entry
        if pos + header_size + packed > offset:
            raise ValueError('Shader archive extends into PAK index')
        pak.seek(pos)
        if pak.read(header_size)[8:] != index[entry + 8:entry + header_size]:
            raise ValueError('Shader entry metadata mismatch')
        output = bytearray()
        for i in range(blocks):
            begin, stop = struct.unpack_from('<QQ', index, entry + 52 + i * 16)
            if begin != pak.tell() or not begin < stop <= pos + header_size + packed:
                raise ValueError('Invalid shader block bounds')
            output.extend(inflate(pak.read(stop - begin), min(block_size, raw - len(output))))
        if pak.tell() != pos + header_size + packed:
            raise ValueError('Unexpected trailing shader data')
        return output


def load_archive(payload):
    if len(payload) < U32.size:
        raise ValueError('Missing shader count')
    count, = U32.unpack_from(payload)
    start = 4 + RECORD.size * count
    if not count or start > len(payload):
        raise ValueError('Invalid shader count')
    entries = {}
    cursor = 0
    for key, offset, packed, raw, stage in RECORD.iter_unpack(memoryview(payload)[4:start]):
        if key in entries or offset != cursor or not 0 < packed <= raw <= 16 << 20 or stage > 5:
            raise ValueError(f'Invalid record {key.hex()}')
        entries[key] = (stage, start + offset, packed, raw)
        cursor += packed
    if start + cursor != len(payload):
        raise ValueError('Archive size mismatch')
    return entries


def split_shader(payload, entry):
    stage, offset, packed, raw = entry
    data = memoryview(payload)[offset:offset + packed]
    code = inflate(data, raw) if packed < raw else bytes(data)
    # FShaderResourceTable: resource bits, four token streams and layout hashes.
    start = 4
    for _ in range(5):
        count, = U32.unpack_from(code, start)
        start += 4 + 4 * count
        if start > raw:
            raise ValueError('Truncated resource table')
    if code[start:start + 4] != b'DXBC' or raw - start < 32:
        raise ValueError('Missing DXBC container')
    size, chunks = struct.unpack_from('<II', code, start + 24)
    end = start + size
    if size < 32 + 4 * chunks or end > raw - 14 or code[end:end + 5] != b'p\x05\0\0\0':
        raise ValueError('Invalid shader length or optional data')
    if U32.unpack_from(code, raw - 4)[0] != raw - end:
        raise ValueError('Invalid shader metadata size')
    for i in range(chunks):
        chunk = start + U32.unpack_from(code, start + 32 + 4 * i)[0]
        if chunk + 8 > end or chunk + 8 + U32.unpack_from(code, chunk + 4)[0] > end:
            raise ValueError('Invalid DXBC chunk bounds')
        if code[chunk:chunk + 4] in (b'SHEX', b'SHDR'):
            if U32.unpack_from(code, chunk + 8)[0] >> 16 != (1, 3, 4, 0, 2, 5)[stage]:
                raise ValueError('Shader stage mismatch')
            break
    else:
        raise ValueError('Missing shader instructions')
    return code[:start], code[start:end], code[end:]
