"""Write Gravel's retargeted material packages to an isolated UE 4.17 v4 patch."""
import os
import zlib
from hashlib import sha1
from pathlib import Path
from struct import Struct, error, pack_into
from tempfile import NamedTemporaryFile

from materials import retarget_materials
from shaders import FOOTER, GAME, PAKS, U32, inflate

_ROOT = b'../../../'
_FORMAT = (0, 0x5A6F12E1, 4)
_ENTRY = Struct('<QQQI20s')
_BLOCK = Struct('<QQ')
_TAIL = Struct('<BI')
_BLOCK_SIZE = 65536


def _string(data, pos):
    length, = U32.unpack_from(data, pos)
    pos += 4
    end = pos + length
    if not 1 < length <= 4096 or end > len(data) or data.find(b'\0', pos, end) != end - 1:
        raise ValueError('Invalid PAK string')
    return data[pos:end - 1], end


def _index(pak):
    end = pak.seek(-FOOTER.size, 2)
    encrypted, magic, version, offset, size, digest = FOOTER.unpack(pak.read(FOOTER.size))
    if (encrypted, magic, version) != _FORMAT or offset + size != end or size > 32 << 20:
        raise ValueError(f'Unsupported PAK index: {pak.name}')
    pak.seek(offset)
    data = pak.read(size)
    if sha1(data, usedforsecurity=False).digest() != digest:
        raise ValueError(f'PAK index checksum mismatch: {pak.name}')
    mount, pos = _string(data, 0)
    if not mount.startswith(_ROOT) or not mount.endswith(b'/'):
        raise ValueError(f'Unexpected mount: {mount!r}')
    count, = U32.unpack_from(data, pos)
    pos += 4
    for _ in range(count):
        name, pos = _string(data, pos)
        start = pos
        location, packed, raw, codec, _ = _ENTRY.unpack_from(data, pos)
        pos += _ENTRY.size
        if codec:
            blocks, = U32.unpack_from(data, pos)
            pos += 4 + blocks * _BLOCK.size
        flags, block_size = _TAIL.unpack_from(data, pos)
        pos += _TAIL.size
        if not name.lower().endswith((b'.uasset', b'.umap')):
            continue
        name = mount[len(_ROOT):] + name
        if (not name.startswith((b'Engine/', b'gravel/')) or not name.decode('ascii').isprintable() or b'\\' in name
                or b':' in name or any(part in (b'', b'.', b'..') for part in name.split(b'/'))):
            raise ValueError(f'Unsafe package name: {name!r}')
        if (flags or not 0 < raw <= 256 << 20 or location + pos - start + packed > offset
                or codec not in (0, 1) or (not codec and (packed != raw or block_size))
                or (codec and (block_size != min(raw, _BLOCK_SIZE) or blocks != (raw + block_size - 1) // block_size))):
            raise ValueError(f'Unsupported package layout: {name!r}')
        yield name, data[start:pos]
    if pos != size:
        raise ValueError(f'Trailing PAK index data: {pak.name}')


def _packages():
    # Resolve overrides before reading bodies. Only the shipped chunks are inputs.
    patched = set()
    for suffix in ('_0_P', ''):
        seen = set()
        for chunk in range(27):
            path = PAKS / f'pakchunk{chunk}-WindowsNoEditor{suffix}.pak'
            if chunk and not path.exists():
                continue  # Which of the others exist depends on the DLC.
            with path.open('rb') as pak:
                for name, header in _index(pak):
                    key = name.lower()
                    if key in seen:
                        raise ValueError(f'Ambiguous package priority: {name!r}')
                    seen.add(key)
                    if key not in patched:
                        yield name, pak, header
        patched = seen


def _read(pak, header):
    location, packed, raw, codec, digest = _ENTRY.unpack_from(header)
    pak.seek(location)
    if pak.read(len(header)) != b'\0' * 8 + header[8:]:
        raise ValueError('Local package header mismatch')
    if codec:
        data = bytearray()
        checksum = sha1(usedforsecurity=False)
        for start, stop in _BLOCK.iter_unpack(memoryview(header)[_ENTRY.size + 4:-_TAIL.size]):
            if start != pak.tell() or not 0 < stop - start <= 2 * _BLOCK_SIZE or stop > location + len(header) + packed:
                raise ValueError('Invalid compressed package bounds')
            block = pak.read(stop - start)
            checksum.update(block)
            data.extend(inflate(block, min(_BLOCK_SIZE, raw - len(data))))
    else:
        data = pak.read(raw)
        checksum = sha1(data, usedforsecurity=False)
    if pak.tell() != location + len(header) + packed or len(data) != raw or checksum.digest() != digest:
        raise ValueError('Package length or checksum mismatch')
    return data


def _append(out, index, name, data):
    location = out.tell()
    blocks = (len(data) + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    header = bytearray(_ENTRY.size + 4 + blocks * _BLOCK.size + _TAIL.size)
    U32.pack_into(header, _ENTRY.size, blocks)
    _TAIL.pack_into(header, len(header) - _TAIL.size, 0, min(len(data), _BLOCK_SIZE))
    out.seek(location + len(header))
    checksum = sha1(usedforsecurity=False)
    source = memoryview(data)
    for i in range(blocks):
        block = zlib.compress(source[i * _BLOCK_SIZE:(i + 1) * _BLOCK_SIZE], 1)
        start = out.tell()
        out.write(block)
        checksum.update(block)
        _BLOCK.pack_into(header, _ENTRY.size + 4 + i * _BLOCK.size, start, out.tell())
    end = out.tell()
    # v4 block offsets are absolute; the local header's entry offset is zero.
    _ENTRY.pack_into(header, 0, 0, end - location - len(header), len(data), 1, checksum.digest())
    out.seek(location)
    out.write(header)
    out.seek(end)
    index.extend(U32.pack(len(name) + 1) + name + b'\0')
    pack_into('<Q', header, 0, location)
    index.extend(header)


def write_material_pak(path, entries, sizes, bindings, *, progress):
    def converted_packages():
        total = sum(_ENTRY.unpack_from(header)[1] for _, _, header in _packages())
        done = 0
        for name, pak, header in _packages():
            try:
                data = _read(pak, header)
                converted = retarget_materials(data, entries, sizes, bindings)
                if converted is not data:
                    yield name, converted
                del data, converted
            except (ValueError, zlib.error) as exc:
                raise ValueError(f'{name!r}: {exc}') from exc
            done += _ENTRY.unpack_from(header)[1]
            progress(done / total)

    return write_patch(path, converted_packages())


def write_patch(path, packages):
    """Publish a private patch exclusively, returning the number of changed packages."""
    path = Path(path)
    target = path.resolve()
    if target.is_relative_to(GAME / 'gravel') or target.is_relative_to(GAME / 'Engine'):
        raise ValueError('Refusing to write to the installed game data')
    if os.path.lexists(path):
        raise FileExistsError(path)
    count = 0
    index = bytearray(U32.pack(len(_ROOT) + 1) + _ROOT + b'\0' + U32.pack(0))
    with NamedTemporaryFile(dir=path.parent) as out:
        try:
            for name, data in packages:
                _append(out, index, name, data)
                count += 1
                del data
        except error as exc:
            raise ValueError('Truncated PAK metadata') from exc
        if not count:
            raise ValueError('No packages found')
        U32.pack_into(index, 5 + len(_ROOT), count)
        offset = out.tell()
        out.write(index)
        out.write(FOOTER.pack(*_FORMAT, offset, len(index), sha1(index, usedforsecurity=False).digest()))
        out.flush()
        os.link(out.name, path)
    return count
