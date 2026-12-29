"""Build or independently inspect Gravel's private patch with our choices in the graphics menu."""
import argparse
from collections import namedtuple
from hashlib import sha256
from pathlib import Path
from struct import Struct, pack, pack_into, unpack_from

from material_pak import _index, _packages, _read, write_patch
from menu_fx import _SERIAL, _TAG, _hashes
from shaders import FOOTER, PAKS, U32, read_pak

_PATCH = 'pakchunk0-WindowsNoEditor_3_P.pak'
_TABLES = b'gravel/Content/assets/data/datatables/tables/VideoOptions/'
_ANTIALIAS = _TABLES + b'AntialiasDataTable.uasset'
_CAP = _TABLES + b'AdvancedSettings/FpsCap_DataTable.uasset'
_COMMANDS = _TABLES + b'VideoSettingsData.uasset'
# Shadows, motion blur and reflections share this one with ambient occlusion, which gets a copy of its own.
_LEVELS = _TABLES + b'GenericOff_LMH.uasset'
_OCCLUSION = _TABLES + b'OcclusionDataTable.uasset'
_PAGE = b'gravel/Content/assets/ui/Pages/MainMenu/Options/ListVideoOptions.uasset'
_STOCK = {
    _ANTIALIAS: '6a1f8de1e750c85e4ea3d72bb1dfc45e3f1bd21ba057973b2e56afa4d64a47b9',
    _CAP: '13add1e33524009d6fff09c3175a7b4191f54cfc0575b10d7d92d0db5a7f66a9',
    _COMMANDS: '13cb303ecad4817213ba34f75e6cf4e992f955204d14c75aab3342211311c936',
    _LEVELS: 'af60e1fd6a889fa47ee404e9b4e07eaba2b3368fdd78ed847e5e054a6083d624',
    _PAGE: 'd48fd49fd7572cc9a127bdfd315b8449ed0fb49f06696a34711647f5aeec2f89',
}
# SetSwitchValues(AmbientOcclusion, VideoOptionsSet.AO, GenericOff_LMH) in the page's bytecode: where the last
# argument is, counted from the first export.
_PAGE_CALL = 0x4e57e - 0x4cf84

# Setting: table of its choices, what every stock choice also runs, {new choice: commands}. The variables are those
# of options.inc. The new name is the row name and what videosettings.sav keeps. The stock game knows none of them:
# it runs no command, so its own default stays, and shows its first choice without saving that.
_SETTINGS = {
    b'Antialias': (_ANTIALIAS, b'r.ScreenPercentage 100|gravel.Upscaler 0', {
        b'%s %s' % (scaler, mode): b'r.PostProcessAAQuality 6|r.ScreenPercentage %s|gravel.Upscaler %d' % (scale, value)
        for value, scaler in enumerate((b'FSR 3', b'FSR 4', b'FSR 4 Lite'), 1)
        # UE rounds up, then to a multiple of 4: 66.67 would render 2564x1444 instead of 2560x1440 at 4K.
        for mode, scale in ((b'Native AA', b'100'), (b'Quality', b'66.66'), (b'Balanced', b'58.8'),
                            (b'Performance', b'50'))
    }),
    b'AO': (_OCCLUSION, b'gravel.AmbientOcclusion 0|gravel.RayTracedShadows 0', {
        b'CORTAO': b'r.AmbientOcclusionLevels 3|gravel.AmbientOcclusion 1|gravel.RayTracedShadows 0',
        # Both replace the same thing, and share the ray scene, which costs the most.
        b'Ray Traced': b'r.AmbientOcclusionLevels 3|gravel.AmbientOcclusion 2|gravel.RayTracedShadows 1',
    }),
    b'FpsCap': (_CAP, b'gravel.FrameGeneration 0|gravel.AntiLag 0', {
        b'Frame Generation %dx' % images: b't.MaxFPS 0|gravel.FrameGeneration %d|gravel.AntiLag 1' % images
        for images in (2, 3)
    }),
}
# These rows look their choices up here in upper case and put a character in front of one that is missing.
# Only the FPS cap shows the bare name.
_TEXTS = tuple(f'gravel/Content/Localization/common_txt/{culture}/common_txt.locres'.encode()
               for culture in ('de', 'en-GB', 'en-US', 'es-ES', 'es-MX', 'fr', 'it', 'ja', 'pt-BR'))
_TEXT_PAK = PAKS / 'pakchunk0-WindowsNoEditor_0_P.pak'
_LOCRES = bytes.fromhex('0e147475674a03fc4a15909dc3377f1b01')  # Magic number and version
_SPACE = pack('<i', -18) + 'GAME_TEXTS_COMMON\0'.encode('utf-16le')

_NAME = Struct('<Q')
_IMPORT = Struct('<QQiQ')
_ROW = 57  # Bytes of a row that only counts for its name
_ROWS = 45  # Row struct property, None, object GUID flag, row count
_STRUCTS = 33 + 4 + 49  # Array property, element count, struct property
_Header = namedtuple('_Header', 'summary fields names imports exports depends serials')


def _header(data):
    summary = 24 + 20 * U32.unpack_from(data, 20)[0]
    total, = U32.unpack_from(data, summary)
    p = summary + 13  # TotalHeaderSize and FString("None")
    count, pos, ne, exports, ni, imports, depends = unpack_from('<4xii8x5i', data, p)
    if (pos != p + 156 or imports + ni * _IMPORT.size != exports or exports + ne * 104 != depends
            or depends + ne * 4 + 4 != total or any(data[p + 40:p + 56])
            or unpack_from('<3I', data, p + 72) != (1, ne, count)
            or unpack_from('<Iq', data, p + 128) != (total - 4, len(data) - 4)
            or unpack_from('<iI', data, p + 148) != (-1, total) or data[-4:] != data[:4]):
        raise ValueError('Unexpected package summary or table offsets')
    names = []
    for _ in range(count):
        length, = U32.unpack_from(data, pos)
        end = pos + 8 + length
        name = bytes(data[pos + 4:end - 5])
        if end > imports or data[pos:end] != _name(name):
            raise ValueError(f'Invalid name or case hashes at {pos}')
        names.append(name)
        pos = end
    serials = [_SERIAL.unpack_from(data, at + 28) for at in range(exports, depends, 104)]
    cursor = total
    for size, start in serials:
        if start != cursor or size <= 0:
            raise ValueError(f'Invalid serial range at {start}')
        cursor += size
    if pos != imports or cursor != len(data) - 4:
        raise ValueError('Unexpected gap in the package')
    return _Header(summary, p, names, imports, exports, depends, serials)


def _string(text):
    return U32.pack(len(text) + 1) + text + b'\0' if text else U32.pack(0)


def _name(name):
    return _string(name) + _hashes(name)


def _text(data, at):
    length, = U32.unpack_from(data, at)
    text = bytes(data[at + 4:at + 3 + length])
    if data[at:at + 4 + length] != _string(text):
        raise ValueError(f'Invalid string at {at}')
    return text, at + 4 + length


def _build(data, start, stop, body, names, imports=b'', export=0):
    """Replace data[start:stop], which `export` holds if the size changes, and the names. Append the imports."""
    h = _header(data)
    # FNames ignore case. The page itself has a few that only differ in it.
    if {name.lower() for name in names if name not in h.names} & {name.lower() for name in h.names}:
        raise ValueError('Ambiguous package names')
    names_at = h.fields + 156
    table = b''.join(map(_name, names))
    named = names_at + len(table) - h.imports
    grown = named + len(imports)
    delta = len(body) - (stop - start)
    head = bytearray(data[:names_at])
    p = h.fields
    for at in (p + 4, p + 80):
        U32.pack_into(head, at, len(names))
    for at, by in ((h.summary, grown), (p + 24, grown), (p + 28, len(imports) // _IMPORT.size), (p + 32, named),
                   (p + 36, grown), (p + 128, grown), (p + 152, grown)):
        U32.pack_into(head, at, U32.unpack_from(data, at)[0] + by)
    pack_into('<q', head, p + 132, len(data) - 4 + grown + delta)
    entries = bytearray(data[h.exports:h.depends])
    for i, (size, offset) in enumerate(h.serials, 1):
        _SERIAL.pack_into(entries, i * 104 - 76, size + delta * (i == export),
                          offset + grown + delta * (0 < export < i))
    result = b''.join((head, table, data[h.imports:h.exports], imports, entries,
                       data[h.depends:start], body, data[stop:]))
    _header(result)
    return result


def _table(data, row=None):
    """The names, the offset and size of the only export, and its row count."""
    h = _header(data)
    (size, start), = h.serials
    count, = U32.unpack_from(data, start + _ROWS - 4)
    if h.names[_NAME.unpack_from(data, start)[0]] != b'RowStruct' or (row and size != _ROWS + count * row):
        raise ValueError('Unexpected data table')
    return h.names, start, size, count


def _choices(data):
    names, start, size, _ = _table(data, _ROW)
    return [names[_NAME.unpack_from(data, at)[0]] for at in range(start + _ROWS, start + size, _ROW)]


def _add_choices(data, choices, stem=b'', renamed=b''):
    names, start, size, count = _table(data, _ROW)
    at, stop = start + _ROWS, start + size
    row = data[stop - _ROW + _NAME.size:stop]
    body = b''.join((U32.pack(count + len(choices)), data[at:stop],
                     *(_NAME.pack(len(names) + i) + row for i in range(len(choices)))))
    return _build(data, at - 4, stop, body, [name.replace(stem, renamed) for name in names] + list(choices), export=1)


def _entries(names, pairs):
    def tag(field, text):
        index, = (i for i, name in enumerate(names) if name.startswith(field))
        value = _string(text)
        return _TAG.pack(index, names.index(b'StrProperty'), len(value), 0, 0) + value

    end = _NAME.pack(names.index(b'None'))
    return b''.join(tag(b'Value_8_', choice) + tag(b'ConsoleCommand_7_', command) + end for choice, command in pairs)


def _commands(data):
    """{setting: (offset, offset of its commands, end of them, [(choice, console command)])}"""
    names, start, size, count = _table(data)
    rows = {}
    at = start + _ROWS
    for _ in range(count):
        row = at
        _, at = _text(data, row + _NAME.size + _TAG.size)
        length, = U32.unpack_from(data, at + 16)
        used, = U32.unpack_from(data, at + 33)
        inner, = U32.unpack_from(data, at + 37 + 16)
        pos, end = at + _STRUCTS, at + 33 + length
        pairs = []
        for _ in range(used):
            choice, pos = _text(data, pos + _TAG.size)
            command, pos = _text(data, pos + _TAG.size)
            pos += _NAME.size
            pairs.append((choice, command))
        if inner != end - at - _STRUCTS or data[at + _STRUCTS:end] != _entries(names, pairs):
            raise ValueError(f'Unexpected commands at {at}')
        rows[names[_NAME.unpack_from(data, row)[0]]] = row, at, end, pairs
        at = end + _NAME.size
    if at != start + size or len(rows) != count:
        raise ValueError('Unexpected command table')
    return rows


def _add_commands(data):
    # UPlayer::ConsoleCommand splits at '|'. ApplyVideoSettings itself only splits the foliage distance, at ';'.
    names, start, size, _ = _table(data)
    body = bytearray()
    for setting, (row, at, end, pairs) in _commands(data).items():
        head = bytearray(data[row:at + _STRUCTS])
        entries = data[at + _STRUCTS:end]
        if setting in _SETTINGS:
            _, reset, choices = _SETTINGS[setting]
            pairs = [(choice, command + b'|' + reset) for choice, command in pairs] + list(choices.items())
            entries = _entries(names, pairs)
            at -= row
            U32.pack_into(head, at + 16, len(entries) + _STRUCTS - 33)
            U32.pack_into(head, at + 33, len(pairs))
            U32.pack_into(head, at + 37 + 16, len(entries))
        body += head + entries + data[end:end + _NAME.size]
    return _build(data, start + _ROWS, start + size, body, names, export=1)


def _page_table(data):
    """Offset of the ambient occlusion row's table reference in the page, and the package it names."""
    h = _header(data)
    at = h.serials[0][1] + _PAGE_CALL
    ref, = unpack_from('<i', data, at)

    def imported(ref):
        if not (h.imports - h.exports) // _IMPORT.size <= ref < 0:
            raise ValueError('Invalid import reference')
        package, kind, outer, name = _IMPORT.unpack_from(data, h.imports + (-ref - 1) * _IMPORT.size)
        return h.names[package], h.names[kind], outer, h.names[name]

    package, kind, outer, name = imported(ref)
    path = imported(outer)[3]
    if ((data[at - 1], data[at + 4]) != (0x20, 0x16) or (package, kind) != (b'/Script/Engine', b'DataTable')
            or path.rpartition(b'/')[2] != name):
        raise ValueError('Unexpected ambient occlusion table')
    return at, path


def _package(path):
    return path.replace(b'gravel/Content/', b'/Game/', 1).removesuffix(b'.uasset')


def _use_table(data):
    at, path = _page_table(data)
    if path != _package(_LEVELS):
        raise ValueError(f'Unexpected ambient occlusion table: {path!r}')
    h = _header(data)
    path = _package(_OCCLUSION)
    index = h.names.index
    ref = (h.imports - h.exports) // _IMPORT.size - 1
    imports = (_IMPORT.pack(index(b'/Script/CoreUObject'), index(b'Package'), 0, len(h.names))
               + _IMPORT.pack(index(b'/Script/Engine'), index(b'DataTable'), ref, len(h.names) + 1))
    return _build(data, at, at + 4, pack('<i', ref - 1), [*h.names, path, path.rpartition(b'/')[2]], imports)


def _add_texts(data):
    """Every new choice under its own name, in the first namespace of a .locres file."""
    strings, = unpack_from('<q', data, len(_LOCRES))
    at = len(_LOCRES) + 8 + 4
    keys = at + len(_SPACE)
    count, = U32.unpack_from(data, strings)
    if data[:len(_LOCRES)] != _LOCRES or data[at:keys] != _SPACE or not keys + 4 < strings < len(data):
        raise ValueError('Unexpected localization file')
    choices = [choice for _, _, choices in _SETTINGS.values() for choice in choices]
    added = b''.join(_string(choice.upper()) + pack('<II', 0, count + i) for i, choice in enumerate(choices))
    return b''.join((_LOCRES, pack('<q', strings + len(added)), data[at - 4:keys],
                     U32.pack(U32.unpack_from(data, keys)[0] + len(choices)), added, data[keys + 4:strings],
                     U32.pack(count + len(choices)), data[strings + 4:], *map(_string, choices)))


def _patched():
    stock = {}
    for path, pak, header in _packages():
        if path == _OCCLUSION:
            raise ValueError(f'The game already has {path!r}')
        if path in _STOCK:
            stock[path] = bytes(_read(pak, header))
            if sha256(stock[path]).hexdigest() != _STOCK[path]:
                raise ValueError(f'Unrecognized stock package: {path!r}')
    if stock.keys() != _STOCK.keys():
        raise ValueError('Missing stock menu packages')
    new = {table: choices for table, _, choices in _SETTINGS.values()}
    return {
        _ANTIALIAS: _add_choices(stock[_ANTIALIAS], new[_ANTIALIAS]),
        _CAP: _add_choices(stock[_CAP], new[_CAP]),
        _OCCLUSION: _add_choices(stock[_LEVELS], new[_OCCLUSION], b'GenericOff_LMH', b'OcclusionDataTable'),
        _COMMANDS: _add_commands(stock[_COMMANDS]),
        _PAGE: _use_table(stock[_PAGE]),
        **{path: _add_texts(bytes(read_pak(_TEXT_PAK, path.decode()))) for path in _TEXTS},
    }


def verify(path):
    """Reopen the overlay, compare every byte with a fresh patch and decode what the menu will offer and run."""
    expected = _patched()
    with Path(path).open('rb') as pak:
        entries = dict(_index(pak))
        pak.seek(-FOOTER.size, 2)
        offset = FOOTER.unpack(pak.read(FOOTER.size))[3]
        pak.seek(offset)
        if (entries.keys() != expected.keys() - set(_TEXTS)
                or pak.read(18) != pack('<I10sI', 10, b'../../../\0', len(expected))):
            raise ValueError('Expected exactly the menu packages in the overlay')
        found = {name: _read(pak, header) for name, header in entries.items()}
    found.update((name, read_pak(Path(path), name.decode())) for name in _TEXTS)
    for name, data in found.items():
        if data != expected[name]:
            raise ValueError(f'Unexpected changes in {name!r}')
    if _page_table(found[_PAGE])[1] != _package(_OCCLUSION):
        raise ValueError('The page does not use the ambient occlusion table')
    reports = []
    commands = _commands(found[_COMMANDS])
    for setting, (table, _, _) in _SETTINGS.items():
        pairs = dict(commands[setting][3])
        for choice in _choices(found[table]):
            reports.append(f'{setting.decode()}: {choice.decode()} -> {pairs[choice].decode()}')
    return reports


def write_options_pak(directory):
    path = directory / _PATCH
    write_patch(path, _patched().items())
    return verify(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help=f'private output path ending in {_PATCH}')
    parser.add_argument('--verify', action='store_true', help='inspect an existing overlay without writing')
    args = parser.parse_args()
    if args.path.name != _PATCH:
        parser.error(f'expected {_PATCH}')
    for report in verify(args.path) if args.verify else write_options_pak(args.path.parent):
        print(report)


if __name__ == '__main__':
    main()
