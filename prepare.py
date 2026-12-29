"""Make the folder that Gravel runs from: links to the installed game plus the files converted for Vulkan.

OUT is made for ROOT/gravel-native/game, its links only fit there. It appears when it is complete, never before.
"""
import argparse
import contextlib
import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import traceback
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPILE = HERE / 'build/compile'
SOURCES = ('compile.cpp', 'cook.py', 'global_cache.py', 'library.py', 'material_pak.py', 'materials.py', 'menu_fx.py',
           'menu_options.py', 'prepare.py', 'shaders.py')
STAMP = '.cook'
SPACE = 2_500_000_000

EXECUTABLE = 'gravel.x86_64'
EXECUTABLE_SHA256 = '8041b51811241dbd9bfe6fb17c66dbc44c4d01d8e36283b2d71ae8ef3a7221ab'  # As in `run`
# eON finds the game's folder through /proc/self/exe, which a link would lead back to the installed game.
COPIES = (EXECUTABLE, 'VPFS_registry.vpfsdb')
LINKS = ('SDLGamepad.config', 'gravel.vpfs', 'icon.png', 'icudt52l.dat', 'libfreetype.so.6', 'libopenal.so.1',
         'libpng16.so.16', 'libsteam_api.so', 'libz.so.1', 'steam_appid.txt')
BINARIES = 'gravel/Binaries/Win64'  # The game's working directory. It writes a file named Rep there.
PAKS = 'gravel/Content/Paks'
NEEDED = tuple(f'{PAKS}/pakchunk0-WindowsNoEditor{suffix}.pak' for suffix in ('', '_0_P'))
CONVERTED = ('Engine/GlobalShaderCache-SF_VULKAN_SM5.bin', 'gravel/Content/ShaderArchive-SF_VULKAN_SM5.ushaderbytecode',
             *(f'{PAKS}/pakchunk0-WindowsNoEditor_{i}_P.pak' for i in (1, 2, 3)))
# The startup logos. The game starts without them.
SKIPPED = {'gravel/Content/Movies/UE4_Logo.mp4', 'gravel/Content/Movies/milestone.mp4', *CONVERTED}


class Failure(Exception):
    """One plain sentence for the user."""


def cook_id(*, fresh=False):
    """Name this converter: its sources and the libraries behind it. Packages carry the answer in cook-id."""
    with contextlib.suppress(FileNotFoundError):
        if not fresh and (known := (HERE / 'cook-id').read_text().strip()):
            return known
    digest = sha256(subprocess.run([COMPILE, '--version'], stdout=subprocess.PIPE, check=True).stdout)
    for name in SOURCES:
        digest.update(name.encode() + b'\0' + sha256((HERE / name).read_bytes()).digest())
    return digest.hexdigest()


def inputs(root):
    """{name: [size, mtime]} of every game file that the overlay is made from."""
    paks = (f'{PAKS}/pakchunk{chunk}-WindowsNoEditor{suffix}.pak' for chunk in range(27) for suffix in ('', '_0_P'))
    found = {}
    for name in (*COPIES, *paks):
        with contextlib.suppress(FileNotFoundError):
            info = (root / name).stat()
            found[name] = [info.st_size, info.st_mtime_ns]
    return found


def links(root):
    """{name: target} of everything that stays in the game, relative to ROOT/gravel-native/game."""
    names = list(LINKS)
    for top in ('Engine', 'gravel'):
        for folder, folders, files in os.walk(root / top, followlinks=True):
            folder = Path(folder).relative_to(root)
            if folder.as_posix() == 'gravel':
                folders[:] = [name for name in folders if name != 'Binaries']  # Windows programs and run-time files
            names.extend(path for name in files if (path := (folder / name).as_posix()) not in SKIPPED)
    return {name: '../' * (name.count('/') + 2) + name for name in names}


def current(root, folder):
    """Tell why `folder` is not a complete overlay by this converter from these game files, or None."""
    try:
        stamp = json.loads((folder / STAMP).read_text())
        if stamp['cook'] != cook_id():
            return 'made by another converter'
        if stamp['game'] != inputs(root):
            return 'made from other game files'
        for name, size in stamp['made'].items():
            if (folder / name).lstat().st_size != size:
                return f'{name} has changed'
        for name, target in links(root).items():
            path = folder / name
            if path.is_symlink() and os.readlink(path) != target:
                return f'{name} leads elsewhere'
            path.lstat()
        if not (folder / BINARIES).is_dir():
            return f'no {BINARIES}'
    except (OSError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
        return f'incomplete: {exc!r}'
    return None


def check_game(root):
    if not (root / EXECUTABLE).is_file() or not (root / 'gravel.vpfs').is_file():
        raise Failure('The native Linux version of Gravel is not installed here. In Steam, open the properties of the game, '
                      'turn off the forced compatibility tool (Proton) and let Steam download the game again.')
    if sha256((root / EXECUTABLE).read_bytes()).hexdigest() != EXECUTABLE_SHA256:
        raise Failure('This version of Gravel is not supported. Verify the game files in Steam, '
                      'or look for a newer Gravel Native.')
    if missing := [name for name in (*COPIES, *LINKS, *NEEDED) if not (root / name).is_file()]:
        raise Failure(f'The game file {missing[0]} is missing. Verify the game files in Steam and try again.')


def prepare(root, out):
    check_game(root)
    if not os.access(COMPILE, os.X_OK):
        raise Failure('The shader converter is missing. Download Gravel Native again.')
    if os.path.lexists(out):
        raise Failure(f'{out} already exists.')
    if not out.parent.is_dir():
        raise Failure(f'The folder {out.parent} does not exist.')
    if shutil.disk_usage(out.parent).free < SPACE:
        raise Failure('There is not enough space. Free 2.5 GB on the drive with the game and try again.')
    stamp = {'cook': cook_id(), 'game': inputs(root)}
    output = sys.stdout  # cook() has reports of its own, which go to stderr.
    shown = -1

    def progress(share):
        nonlocal shown
        if (percent := int(share * 99)) > shown:  # 100 is for the finished folder.
            shown = percent
            print('progress', percent, file=output, flush=True)

    progress(0)
    os.environ['GRAVEL_GAME'] = str(root)  # Before shaders.py is imported
    from cook import cook

    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.gravel-cook-') as tmp:
        game = Path(tmp) / 'game'
        with contextlib.redirect_stdout(sys.stderr):
            cook(game, materials=True, progress=progress)
        (game / BINARIES).mkdir(parents=True)
        for name in COPIES:
            shutil.copyfile(root / name, game / name)
        (game / EXECUTABLE).chmod(0o755)
        for name, target in links(root).items():
            path = game / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(target)
        made = (*CONVERTED, *COPIES)
        for name in made:
            with (game / name).open('rb') as file:
                os.fsync(file.fileno())  # A power cut must not leave a stamp beside unwritten files.
        stamp['made'] = {name: (game / name).stat().st_size for name in made}
        with (game / STAMP).open('x') as file:
            json.dump(stamp, file, indent=1)
            file.flush()
            os.fsync(file.fileno())
        os.rename(game, out)
    print('progress 100', flush=True)


def explain(exc):
    if isinstance(exc, Failure):
        return str(exc)
    if isinstance(exc, KeyboardInterrupt):
        return 'Stopped.'
    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
        return 'The drive is full. Free 2.5 GB on the drive with the game and try again.'
    if isinstance(exc, subprocess.CalledProcessError) and exc.returncode != 1:  # 1: it refused a shader.
        return 'The shader converter does not run on this system. Download Gravel Native again.'
    if isinstance(exc, OSError):
        return f'Could not read or write a file: {exc.strerror or exc}.'
    if isinstance(exc, MemoryError):
        return 'There is not enough memory. Close other programs and try again.'
    # The parsers check all they read, so what they refuse is not the game they were written for.
    return 'The game files are damaged or changed by a mod. Verify the game files in Steam and try again.'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', type=Path, metavar='ROOT', help='the folder of the installed game')
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('out', type=Path, nargs='?', metavar='OUT', help='new folder to make')
    action.add_argument('--current', type=Path, metavar='DIR', help='succeed if DIR is complete and up to date')
    action.add_argument('--id', action='store_true', help="print this converter's id, for the file cook-id of a package")
    args = parser.parse_args(argv)
    if not args.id and not args.game:
        parser.error('--game is required')
    if args.id:
        print(cook_id(fresh=True))
        return 0
    root = args.game.resolve()
    if args.current:
        if reason := current(root, args.current):
            print(reason, file=sys.stderr)
        return 1 if reason else 0
    try:
        prepare(root, args.out.absolute())
    except (Exception, KeyboardInterrupt) as exc:
        if not isinstance(exc, (Failure, KeyboardInterrupt)):
            traceback.print_exc()
        print(explain(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    # Stopping has to remove the unfinished folder.
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, signal.default_int_handler)
    sys.exit(main())
