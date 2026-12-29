"""Build or independently inspect Gravel's private menu fire patch."""
import argparse
from hashlib import sha256
from pathlib import Path
from struct import Struct, pack, pack_into, unpack_from
from zlib import crc32

from material_pak import _index, _packages, _read, write_patch
from shaders import FOOTER, U32

_PATCH = 'pakchunk0-WindowsNoEditor_2_P.pak'
_MENU = b'gravel/Content/Maps/menu/menu.umap'
# Only these two monolithic cooks have been checked for embedded file offsets.
# Stock digest, one-based component export, emitter name.
_MAPS = {
    _MENU: ('80b723327c045cb09feae99db0bbc33a768b7171ba6dc78f05db36ba85a63524', 53, b'fire_gravel3'),
    b'gravel/Content/Maps/menu/Game/FX.umap': (
        '5ed2fccb4507561ecc5bd8a47d0bffecaaa57a8d0ef068c8973700e7cec5b8ac', 12, b'fire_gravel'),
}
_PROPERTY = b'SecondsBeforeInactive'
_TAG = Struct('<QQiiB')  # two unnumbered FNames, size, array index, no property GUID
_SERIAL = Struct('<qq')
_BULK = Struct('<IIIq')


def _hashes(name):
    # UE4 ANSI Strihash_DEPRECATED and case-preserving StrCrc32, low 16 bits.
    value = 0
    for char in name.upper():
        entry = ((value ^ char) & 255) << 24
        for _ in range(8):
            entry = ((entry << 1) ^ (0x04c11db7 if entry & 0x80000000 else 0)) & 0xffffffff
        value = (value >> 8) ^ entry
    return pack('<HH', value & 65535, crc32(name.decode('ascii').encode('utf-32le')) & 65535)


def _inspect(path, data, patched):
    _, component, actor = _MAPS[path]
    summary = 24 + 20 * U32.unpack_from(data, 20)[0]
    total, = U32.unpack_from(data, summary)
    p = summary + 13  # TotalHeaderSize and FString("None")
    count, pos, ne, exports, ni, imports, depends = unpack_from('<4xii8x5i', data, p)
    if (pos != p + 156 or imports + ni * 28 != exports or exports + ne * 104 != depends
            or depends + ne * 4 + 4 != total or unpack_from('<3I', data, p + 72) != (1, ne, count)
            or unpack_from('<Iq', data, p + 128) != (total - 4, len(data) - 4)
            or unpack_from('<iI', data, p + 148) != (-1, total) or data[-4:] != data[:4]):
        raise ValueError('Unexpected package summary or table offsets')
    names = []
    for _ in range(count):
        length, = U32.unpack_from(data, pos)
        end = pos + 4 + length
        name = bytes(data[pos + 4:end - 1])
        if not length or end + 4 > imports or data[end - 1] or data[end:end + 4] != _hashes(name):
            raise ValueError(f'Invalid name or case hashes at {pos}')
        names.append(name)
        pos = end + 4
    if pos != imports or names.count(_PROPERTY) != int(patched):
        raise ValueError('Unexpected name table')

    def export(ref):
        if not 1 <= ref <= ne:
            raise ValueError('Invalid export reference')
        return exports + (ref - 1) * 104

    def imported(ref):
        if not -ni <= ref < 0:
            raise ValueError('Invalid import reference')
        package, kind, outer, obj = unpack_from('<QQiQ', data, imports + (-ref - 1) * 28)
        return names[package], names[kind], outer, names[obj]

    def object_info(ref):
        entry = export(ref)
        cls, outer, obj = unpack_from('<i8xiQ', data, entry)
        return imported(cls)[3], names[obj], outer, _SERIAL.unpack_from(data, entry + 28)[1]

    cursor = total
    for i in range(1, ne + 1):
        size, start = _SERIAL.unpack_from(data, export(i) + 28)
        if start != cursor or size <= 0:
            raise ValueError(f'Invalid serial range for export {i}')
        cursor += size
    if cursor != len(data) - 4:
        raise ValueError('Unexpected trailing package data')
    if path == _MENU:
        # BodySetup #13 ends in 470 bytes of inline physics data, not external bulk.
        size, start = _SERIAL.unpack_from(data, export(13) + 28)
        bulk = start + size - 470
        cls, = unpack_from('<i', data, export(13))
        if imported(cls)[3] != b'BodySetup' or _BULK.unpack_from(data, bulk - _BULK.size) != (72, 470, 470, bulk):
            raise ValueError('Invalid BodySetup bulk offset')

    cls, obj, owner, start = object_info(component)
    parent, emitter, _, actor_start = object_info(owner)
    if (cls, obj, parent, emitter) != (b'ParticleSystemComponent', b'ParticleSystemComponent0', b'Emitter', actor):
        raise ValueError('Unexpected menu emitter or component')

    def reference(offset, field):
        key, kind, size, index, guid = _TAG.unpack_from(data, offset)
        if (names[key], names[kind], size, index, guid) != (field, b'ObjectProperty', 4, 0, 0):
            raise ValueError(f'Invalid {field!r} property')
        return unpack_from('<i', data, offset + _TAG.size)[0]

    if reference(actor_start, cls) != component:
        raise ValueError('Emitter points at a different component')
    package, kind, outer, template = imported(reference(start, b'Template'))
    if ((package, kind, template) != (b'/Script/Engine', b'ParticleSystem', b'fire_gravel')
            or imported(outer)[3] != b'/Game/assets/graphics/effects/Fire/fire_gravel'):
        raise ValueError('Unexpected particle template')
    insert = start + _TAG.size + 4
    if patched:
        key, kind, size, index, guid = _TAG.unpack_from(data, insert)
        value, = unpack_from('<f', data, insert + _TAG.size)
        if (names[key], names[kind], size, index, guid, value) != (_PROPERTY, b'FloatProperty', 4, 0, 0, 0.0):
            raise ValueError('Missing or invalid inactivity override')
        return (f'{path.decode()}: {parent.decode()} {emitter.decode()}.{obj.decode()} #{component} @{start} '
                f'Template={template.decode()} {names[key].decode()}={value} @{insert + _TAG.size} '
                f'name hashes={data[imports - 4:imports].hex()}')
    return summary, imports, exports, depends, insert, names


def _patch(path, data):
    digest, component, _ = _MAPS[path]
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'Unrecognized stock map: {path!r}')
    summary, imports, exports, depends, insert, names = _inspect(path, data, False)
    name = U32.pack(len(_PROPERTY) + 1) + _PROPERTY + b'\0' + _hashes(_PROPERTY)
    prop = _TAG.pack(len(names), names.index(b'FloatProperty'), 4, 0, 0) + pack('<f', 0.0)
    result = data if isinstance(data, bytearray) else bytearray(data)
    p = summary + 13
    for offset in (p + 4, p + 80):
        U32.pack_into(result, offset, len(names) + 1)
    for offset in (summary, p + 24, p + 32, p + 36, p + 128, p + 152):
        U32.pack_into(result, offset, U32.unpack_from(data, offset)[0] + len(name))
    pack_into('<q', result, p + 132, len(data) - 4 + len(name) + len(prop))
    for i, entry in enumerate(range(exports, depends, 104), 1):
        size, start = _SERIAL.unpack_from(data, entry + 28)
        if path == _MENU and i == 13:
            bulk = start + size - 470
            pack_into('<q', result, bulk - 8, bulk + len(name))
        if i == component:
            size += len(prop)
        _SERIAL.pack_into(result, entry + 28, size, start + len(name) + (len(prop) if i > component else 0))
    result[insert:insert] = prop
    result[imports:imports] = name
    _inspect(path, result, True)
    return result


def _stock_maps():
    found = set()
    for path, pak, header in _packages():
        if path in _MAPS:
            found.add(path)
            yield path, _patch(path, _read(pak, header))
    if found != _MAPS.keys():
        raise ValueError('Missing stock menu maps')


def verify(path):
    """Reopen the overlay, validate all bytes against stock and decode both overrides."""
    reports = []
    with Path(path).open('rb') as pak:
        entries = dict(_index(pak))
        pak.seek(-FOOTER.size, 2)
        offset = FOOTER.unpack(pak.read(FOOTER.size))[3]
        pak.seek(offset)
        if entries.keys() != _MAPS.keys() or pak.read(18) != pack('<I10sI', 10, b'../../../\0', 2):
            raise ValueError('Expected exactly two menu maps in the overlay')
        for name, expected in _stock_maps():
            data = _read(pak, entries[name])
            if data != expected:
                raise ValueError(f'Unexpected changes in {name!r}')
            reports.append(_inspect(name, data, True))
    return reports


def write_menu_pak(directory):
    path = directory / _PATCH
    write_patch(path, _stock_maps())
    return verify(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help=f'private output path ending in {_PATCH}')
    parser.add_argument('--verify', action='store_true', help='inspect an existing overlay without writing')
    args = parser.parse_args()
    if args.path.name != _PATCH:
        parser.error(f'expected {_PATCH}')
    for report in verify(args.path) if args.verify else write_menu_pak(args.path.parent):
        print(report)


if __name__ == '__main__':
    main()
