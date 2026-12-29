"""Checks prepare.py with a tiny made-up game and converter. Needs neither the game nor build/compile."""
import ast
import contextlib
import errno
import io
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock

import prepare

SOURCE = Path(prepare.__file__).parent
MOVIE = 'gravel/Content/Movies/WallVideo.mp4'


class PrepareTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / 'Gravel'
        extra = ('gravel.run', MOVIE, 'gravel/Content/Movies/UE4_Logo.mp4', 'gravel/Content/Paks/pakchunk3-WindowsNoEditor.pak',
                 'gravel/Binaries/Win64/gravel-Win64-Shipping.exe', 'Engine/Config/controller.vdf', 'gravel-native/old')
        for name in (*prepare.COPIES, *prepare.LINKS, *prepare.NEEDED, *extra):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name)
        self.here = self.base / 'cook'
        (self.here / 'build').mkdir(parents=True)
        (self.here / 'cook-id').write_text('one\n')
        for name in prepare.SOURCES:
            (self.here / name).write_text(name)
        self.compile = self.here / 'build/compile'
        self.compile.write_text('#!/bin/sh\necho 1.0\n')
        self.compile.chmod(0o755)
        self.out = self.root / 'gravel-native/game'
        digest = sha256(prepare.EXECUTABLE.encode()).hexdigest()
        for change in (mock.patch.multiple(prepare, HERE=self.here, COMPILE=self.compile, EXECUTABLE_SHA256=digest, SPACE=1),
                       mock.patch.dict(sys.modules, cook=types.SimpleNamespace(cook=self.cook)), mock.patch.dict(os.environ)):
            change.start()
            self.addCleanup(change.stop)
        self.failure = None

    def cook(self, output, *, materials, progress):
        self.assertTrue(materials)
        self.assertEqual(os.environ['GRAVEL_GAME'], str(self.root))
        print('a report')
        for i, name in enumerate(prepare.CONVERTED, 1):
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('converted')
            progress(i / 5)
            if self.failure and i == 3:
                raise self.failure

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = prepare.main(['--game', str(self.root), *map(str, args)])
        return status, out.getvalue(), err.getvalue()

    def make(self):
        status, out, err = self.run_main(self.out)
        self.assertEqual(status, 0, err)
        return out

    def assertCurrent(self, expected):
        status, _, err = self.run_main('--current', self.out)
        self.assertEqual(status, 0 if expected else 1, err)

    def assertRefused(self, pattern):
        before = sorted(self.out.parent.iterdir())
        status, _, err = self.run_main(self.out)
        self.assertEqual(status, 1)
        self.assertRegex(err.splitlines()[-1], pattern)
        self.assertEqual(sorted(self.out.parent.iterdir()), before)

    def test_complete_overlay(self):
        out = self.make()
        self.assertEqual(out.splitlines(), [f'progress {n}' for n in (0, 19, 39, 59, 79, 99, 100)])
        links, files = {}, set()
        for folder, folders, names in os.walk(self.out):
            for name in folders:
                self.assertFalse((Path(folder) / name).is_symlink())
            for path in (Path(folder) / name for name in names):
                name = path.relative_to(self.out).as_posix()
                if path.is_symlink():
                    links[name] = os.readlink(path)
                else:
                    files.add(name)
        self.assertEqual(files, {*prepare.COPIES, *prepare.CONVERTED, prepare.STAMP})
        self.assertEqual(links.keys(), {*prepare.LINKS, *prepare.NEEDED, MOVIE, 'Engine/Config/controller.vdf',
                                        'gravel/Content/Paks/pakchunk3-WindowsNoEditor.pak'})
        for name, target in links.items():
            self.assertFalse(target.startswith('/'))
            self.assertTrue((self.out / name).samefile(self.root / name), name)
        self.assertTrue(os.access(self.out / prepare.EXECUTABLE, os.X_OK))
        self.assertEqual(list((self.out / prepare.BINARIES).iterdir()), [])
        self.assertCurrent(True)
        # What the game writes while it runs does not matter.
        (self.out / prepare.BINARIES / 'Rep').write_text('replay')
        self.assertCurrent(True)

    def test_moved_into_place_from_staging(self):
        final, self.out = self.out, self.root / '.staging/game'
        self.out.parent.mkdir()
        self.make()
        self.out.rename(final)
        self.out = final
        self.assertCurrent(True)
        self.assertTrue((final / MOVIE).samefile(self.root / MOVIE))

    def test_current_notices_every_missing_file(self):
        self.make()
        for path in [path for path in self.out.rglob('*') if path.is_symlink() or path.is_file()]:
            kept = path.rename(self.base / 'kept')
            with self.subTest(path=path.name):
                self.assertCurrent(False)
            kept.rename(path)
        self.assertCurrent(True)
        converted = self.out / prepare.CONVERTED[2]
        converted.write_text('cut')
        self.assertCurrent(False)

    def test_current_notices_another_converter_or_game(self):
        self.make()
        (self.here / 'cook-id').write_text('two\n')
        self.assertCurrent(False)
        (self.here / 'cook-id').write_text('one\n')
        self.assertCurrent(True)
        pak = self.root / prepare.NEEDED[0]
        before = pak.stat()
        os.utime(pak, ns=(before.st_atime_ns, before.st_mtime_ns + 1000))
        self.assertCurrent(False)
        os.utime(pak, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertCurrent(True)
        new = self.root / 'gravel/Content/Paks/pakchunk5-WindowsNoEditor.pak'  # Another DLC
        new.write_text('new')
        self.assertCurrent(False)
        new.unlink()
        for text in ('', '[]', '{"cook": "one"}'):
            (self.out / prepare.STAMP).write_text(text)
            self.assertCurrent(False)

    def test_failures_leave_nothing_behind(self):
        for failure, pattern in ((OSError(errno.ENOSPC, 'No space left on device'), 'drive is full'),
                                 (ValueError('PAK index checksum mismatch'), 'damaged'), (KeyboardInterrupt(), 'Stopped'),
                                 (subprocess.CalledProcessError(127, 'compile'), 'converter does not run'),
                                 (subprocess.CalledProcessError(1, 'compile'), 'damaged'),
                                 (OSError(errno.EIO, 'Input/output error'), 'Input/output error')):
            with self.subTest(pattern=pattern):
                self.failure = failure
                self.assertRefused(pattern)

    def test_refusals(self):
        with mock.patch.object(prepare, 'SPACE', 1 << 62):
            self.assertRefused('not enough space')
        self.out.mkdir()
        self.assertRefused('already exists')
        self.out.rmdir()
        self.compile.unlink()
        self.assertRefused('converter is missing')
        (self.root / prepare.NEEDED[1]).unlink()
        self.assertRefused('pakchunk0-WindowsNoEditor_0_P.pak is missing')
        (self.root / prepare.EXECUTABLE).write_text('an update')
        self.assertRefused('not supported')
        (self.root / prepare.EXECUTABLE).unlink()
        self.assertRefused('Proton')

    def test_cook_id(self):
        self.assertEqual(prepare.cook_id(), 'one')
        (self.here / 'cook-id').unlink()
        ids = {prepare.cook_id()}
        self.assertEqual(ids, {prepare.cook_id(fresh=True)})
        self.compile.write_text('#!/bin/sh\necho 1.1\n')
        ids.add(prepare.cook_id())
        for name in prepare.SOURCES:
            (self.here / name).write_text('changed')
            ids.add(prepare.cook_id())
        self.assertEqual(len(ids), 2 + len(prepare.SOURCES))

    def test_the_id_covers_all_converter_sources(self):
        found, todo = set(), ['cook.py']
        while todo:
            name = todo.pop()
            if name in found or not (SOURCE / name).exists():
                continue
            found.add(name)
            for node in ast.walk(ast.parse((SOURCE / name).read_text())):
                if isinstance(node, ast.ImportFrom):
                    todo.append(f'{node.module}.py')
                elif isinstance(node, ast.Import):
                    todo.extend(f'{alias.name}.py' for alias in node.names)
        self.assertEqual({*found, 'prepare.py', 'compile.cpp'}, set(prepare.SOURCES))


class ContractTests(unittest.TestCase):
    def test_run_checks_the_same_executable(self):
        self.assertEqual(re.search(r'[0-9a-f]{64}', (SOURCE / 'run').read_text())[0], prepare.EXECUTABLE_SHA256)


if __name__ == '__main__':
    unittest.main()
