"""Offline checks of the graphics menu patch against the installed game."""
import mmap
import re
import struct
import tempfile
import unittest
from pathlib import Path

import menu_options as menu
from material_pak import _packages, _read, write_patch
from shaders import GAME, read_pak

SOURCE = Path(menu.__file__).parent
BRIDGE = (SOURCE / 'options.inc').read_text()


class MenuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stock = {path: bytes(_read(pak, header)) for path, pak, header in _packages() if path in menu._STOCK}
        cls.patched = menu._patched()

    def test_stock_choices_keep_their_order_and_bytes(self):
        sources = {menu._ANTIALIAS: menu._ANTIALIAS, menu._CAP: menu._CAP, menu._OCCLUSION: menu._LEVELS}
        for table, _, choices in menu._SETTINGS.values():
            old, new = self.stock[sources[table]], self.patched[table]
            self.assertEqual(menu._choices(new), menu._choices(old) + list(choices))
            _, start, size, _ = menu._table(old, menu._ROW)
            _, moved, _, _ = menu._table(new, menu._ROW)
            self.assertEqual(new[moved + menu._ROWS:][:size - menu._ROWS], old[start + menu._ROWS:start + size])

    def test_other_settings_are_untouched(self):
        old, new = self.stock[menu._COMMANDS], self.patched[menu._COMMANDS]
        before, after = menu._commands(old), menu._commands(new)
        self.assertEqual(list(before), list(after))
        for setting in before.keys() - menu._SETTINGS.keys():
            (row, _, end, _), (moved, _, stop, _) = before[setting], after[setting]
            self.assertEqual(new[moved:stop + 8], old[row:end + 8], setting)

    def test_every_choice_sets_values_that_the_bridge_knows(self):
        variables = {b'gravel.Upscaler': 'MenuUpscaler', b'gravel.AmbientOcclusion': 'MenuOcclusion',
                     b'gravel.RayTracedShadows': 'MenuTracedShadows',
                     b'gravel.FrameGeneration': 'MenuFrameGeneration', b'gravel.AntiLag': 'MenuAntiLag'}
        before = menu._commands(self.stock[menu._COMMANDS])
        after = menu._commands(self.patched[menu._COMMANDS])
        for setting, (table, reset, choices) in menu._SETTINGS.items():
            stock, pairs = dict(before[setting][3]), dict(after[setting][3])
            self.assertEqual(pairs.keys() - stock.keys(), choices.keys())
            self.assertEqual(pairs.keys(), set(menu._choices(self.patched[table])))
            for choice, command in pairs.items():
                first, *others = command.split(b'|')
                self.assertIn(first, stock.values())
                self.assertEqual(first, stock.get(choice, first))
                # Every choice of a row sets the same variables, or one would survive the change to another.
                self.assertEqual([part.split(b' ')[0] for part in others],
                                 [part.split(b' ')[0] for part in reset.split(b'|')])
                self.assertEqual(choice in stock, all(part.endswith((b' 0', b' 100')) for part in others))
                for part in others:
                    name, value = part.split(b' ')
                    if name == b'r.ScreenPercentage':
                        self.assertTrue(value == b'100' or choice not in stock and 50 <= float(value) < 100)
                        continue
                    self.assertIn(f'u"{name.decode()}"', BRIDGE)
                    self.assertLess(int(value), int(re.search(rf'read\({variables[name]}, (\d+)\)', BRIDGE)[1]))

    def test_render_scales(self):
        pairs = dict(menu._commands(self.patched[menu._COMMANDS])[b'Antialias'][3])
        found = {choice.decode(): command.decode().split('|')[1:] for choice, command in pairs.items()
                 if choice.startswith(b'FSR')}
        self.assertEqual(found, {
            f'{scaler} {mode}': [f'r.ScreenPercentage {scale}', f'gravel.Upscaler {value}']
            for scaler, value in (('FSR 3', 1), ('FSR 4', 2), ('FSR 4 Lite', 3))
            for mode, scale in (('Native AA', '100'), ('Quality', '66.66'), ('Balanced', '58.8'),
                                ('Performance', '50'))})

    def test_occlusion_choices(self):
        # Contact shadows come with traced occlusion only, and every other choice switches them off again.
        for choice, command in menu._commands(self.patched[menu._COMMANDS])[b'AO'][3]:
            occlusion, shadows = {b'CORTAO': (1, 0), b'Ray Traced': (2, 1)}.get(choice, (0, 0))
            self.assertEqual(command.split(b'|')[1:], [b'gravel.AmbientOcclusion %d' % occlusion,
                                                       b'gravel.RayTracedShadows %d' % shadows])

    def test_texts_of_the_new_choices(self):
        def string(data, at):
            length, = struct.unpack_from('<i', data, at)
            size, codec = (length, 'latin1') if length >= 0 else (-2 * length, 'utf-16le')
            return bytes(data[at + 4:at + 4 + size]).decode(codec).rstrip('\0'), at + 4 + size

        def texts(data):
            at, = struct.unpack_from('<q', data, 17)
            end, strings = at, []
            count, = struct.unpack_from('<I', data, at)
            at += 4
            for _ in range(count):
                text, at = string(data, at)
                strings.append(text)
            self.assertEqual(at, len(data))
            result = {}
            spaces, at = struct.unpack_from('<I', data, 25)[0], 29
            for _ in range(spaces):
                space, at = string(data, at)
                keys, = struct.unpack_from('<I', data, at)
                at += 4
                for _ in range(keys):
                    key, at = string(data, at)
                    source, index = struct.unpack_from('<Ii', data, at)
                    at += 8
                    self.assertNotIn((space, key), result)
                    result[space, key] = source, strings[index]
            self.assertEqual(at, end)
            return result

        choices = [choice.decode() for _, _, choices in menu._SETTINGS.values() for choice in choices]
        for path in menu._TEXTS:
            old = texts(read_pak(menu._TEXT_PAK, path.decode()))
            self.assertEqual(texts(self.patched[path]),
                             old | {('GAME_TEXTS_COMMON', choice.upper()): (0, choice) for choice in choices})

    def test_stock_game_falls_back_from_a_saved_choice(self):
        # Then GetCommandByStr returns no command and SetSwitchValues shows the first choice.
        commands = menu._commands(self.stock[menu._COMMANDS])
        for setting, (_, _, choices) in menu._SETTINGS.items():
            known = {choice.lower() for choice, _ in commands[setting][3]}
            for choice in choices:
                self.assertNotIn(choice.lower(), known)
                self.assertIsNone(re.search(rb'_\d+$', choice))  # FName would split it.
        self.assertIn((b'VIDEO_OPTIONS_OFF', b''), commands[b'WeatherEffect'][3])  # It runs empty commands anyway.

    def test_only_ambient_occlusion_gets_the_new_table(self):
        old, new = self.stock[menu._PAGE], self.patched[menu._PAGE]
        (at, before), (moved, after) = menu._page_table(old), menu._page_table(new)
        self.assertEqual((before, after), (menu._package(menu._LEVELS), menu._package(menu._OCCLUSION)))
        first, start = menu._header(old).serials[0][1], menu._header(new).serials[0][1]
        self.assertEqual((old[first:at], old[at + 4:-4]), (new[start:moved], new[moved + 4:-4]))
        a, b = menu._header(old), menu._header(new)
        self.assertEqual(new[b.imports:][:a.exports - a.imports], old[a.imports:a.exports])
        self.assertEqual([size for size, _ in b.serials], [size for size, _ in a.serials])

    def test_pak_round_trip(self):
        with tempfile.TemporaryDirectory() as root:
            reports = menu.write_options_pak(Path(root))
            self.assertEqual(menu.verify(Path(root) / menu._PATCH), reports)
            self.assertIn('AO: CORTAO -> r.AmbientOcclusionLevels 3|gravel.AmbientOcclusion 1|gravel.RayTracedShadows 0',
                          reports)
            self.assertIn('AO: Ray Traced -> r.AmbientOcclusionLevels 3|gravel.AmbientOcclusion 2|gravel.RayTracedShadows 1',
                          reports)
            changed = dict(self.patched)
            changed[menu._CAP] = changed[menu._CAP].replace(b'Generation 3x', b'Generation 4x')
            write_patch(Path(root) / 'changed.pak', changed.items())
            with self.assertRaises(ValueError):
                menu.verify(Path(root) / 'changed.pak')

    def test_bridge_expects_the_code_of_this_game(self):
        def number(name):
            return int(re.search(rf'\b{name} = (\w+)', BRIDGE)[1], 0)

        sites = [(number('registerInt'), number('registerSize'), number('registerHash')),
                 (number('intVariableGet'), number('getSize'), number('getHash'))]
        sites += [tuple(int(word, 0) for word in site) for site in
                  re.findall(r'\{(0x\w+), (\d+), (0x\w+)\}', (SOURCE / 'ring.inc').read_text())]
        self.assertEqual(len(sites), 6)
        with ((GAME / 'gravel.vpfs').open('rb') as file,
              mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as game):
            for address, size, expected in sites:
                at = address - 0x13d8fe230  # Where this gravel.vpfs has the code of the PE
                value = 0xcbf29ce484222325
                for byte in game[at:at + size]:
                    value = (value ^ byte) * 0x100000001b3 % (1 << 64)
                self.assertEqual(value, expected, hex(address))


if __name__ == '__main__':
    unittest.main()
