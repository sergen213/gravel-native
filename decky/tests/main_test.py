import asyncio
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.modules["decky"] = decky = SimpleNamespace(DECKY_USER="deck", DECKY_USER_HOME="/nonexistent")
import main

# Like the AppImage: a parent that waits for a child, which holds the pipe open.
SLOW = 'echo run >> runs; sh -c "%s" & wait'
CLEANS_UP = "trap 'sleep 0.3; touch cleaned; exit 1' TERM; echo \\$\\$ > child.tmp; mv child.tmp child; while :; do sleep 0.05; done"
IGNORES = "trap '' TERM; echo \\$\\$ > child.tmp; mv child.tmp child; while :; do sleep 0.05; done"


class Install(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(main.os, "geteuid", return_value=1000).start()  # The build container runs as root.
        self.root = Path(folder.name)
        decky.DECKY_PLUGIN_DIR = folder.name
        self.plugin = main.Plugin()

    def installer(self, script):
        path = self.root / "bin" / "Gravel-Native-Installer-x86_64.AppImage"
        path.parent.mkdir()
        path.write_text(f"#!/bin/sh\n{script}\n")
        path.chmod(0o755)

    async def child(self):
        async with asyncio.timeout(10):
            while not (self.root / "child").exists():
                await asyncio.sleep(0.01)
        return int((self.root / "child").read_text())

    async def assertGone(self, pid):
        # An orphan stays a zombie until init reaps it.
        async with asyncio.timeout(10):
            while True:
                try:
                    if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                        return
                except (FileNotFoundError, ProcessLookupError):
                    return
                await asyncio.sleep(0.01)

    async def test_result(self):
        self.assertIn("Installer missing", await self.plugin.install())
        self.installer('[ "$1" = --decky-install ] || exit 2; [ -e ok ] || { echo noise >&2; echo Reason. >&2; exit 1; }')
        self.assertEqual(await self.plugin.install(), "Reason.")
        (self.root / "ok").touch()
        self.assertEqual(await self.plugin.install(), "")

    async def test_timeout_kills_a_child_that_ignores_the_request(self):
        self.installer(SLOW % IGNORES)
        mock.patch.object(main, "TIMEOUT", 1).start()
        self.assertIn("timed out", await self.plugin.install())
        await self.assertGone(await self.child())

    async def test_second_request_joins_and_unload_lets_the_child_clean_up(self):
        self.installer(SLOW % CLEANS_UP)
        requests = [asyncio.create_task(self.plugin.install()) for _ in range(2)]
        child = await self.child()
        requests[0].cancel()  # A lost request must not stop the installation.
        await asyncio.wait(requests[:1])
        requests.append(asyncio.create_task(self.plugin.install()))
        await asyncio.sleep(0.1)
        self.assertFalse(requests[1].done() or requests[2].done())
        self.assertEqual((self.root / "runs").read_text(), "run\n")
        await self.plugin._unload()
        await self.assertGone(child)
        self.assertTrue((self.root / "cleaned").exists())
        await asyncio.wait(requests)
        self.assertTrue(all(request.cancelled() for request in requests))


if __name__ == "__main__":
    unittest.main()
