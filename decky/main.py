import asyncio
import os
from pathlib import Path
import signal

import decky

# Converting the shaders takes one to ten minutes, longer on a slow drive.
TIMEOUT = 60 * 60


async def stop(proc: asyncio.subprocess.Process) -> None:
    """Stop the whole session. The AppImage runtime can exit before the installer behind it."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        # The installer needs a moment to delete its unfinished files. Decky kills an unloading plugin after 5 seconds.
        for _ in range(30):
            await asyncio.sleep(0.1)
            os.killpg(proc.pid, 0)
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await proc.wait()


class Plugin:
    installation: asyncio.Task | None = None

    async def install(self) -> str:
        # A reloaded Steam interface can ask again while the first installation still runs.
        if self.installation is None or self.installation.done():
            self.installation = asyncio.create_task(self._run_installer())
        return await asyncio.shield(self.installation)

    async def _unload(self) -> None:
        if self.installation is not None and not self.installation.done():
            self.installation.cancel()
            await asyncio.wait([self.installation])

    async def _run_installer(self) -> str:
        if os.geteuid() == 0:
            return "Run Gravel Native as the Steam user, not root."

        root = Path(decky.DECKY_PLUGIN_DIR)
        installer = root / "bin" / "Gravel-Native-Installer-x86_64.AppImage"
        if not root.is_absolute() or installer.parent.is_symlink() or installer.is_symlink() or not installer.is_file():
            return "Installer missing or invalid. Reinstall the Gravel Native plugin ZIP."

        # Don't pass the loader's private library paths to the AppImage.
        env = {
            "HOME": decky.DECKY_USER_HOME,
            "USER": decky.DECKY_USER,
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "APPIMAGE_EXTRACT_AND_RUN": "1",
        }
        try:
            proc = await asyncio.create_subprocess_exec(
                installer, "--decky-install", cwd=root, env=env, start_new_session=True,
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            return f"Could not start the bundled installer: {exc.strerror}."
        try:
            _, stderr = await asyncio.wait_for(proc.communicate(), timeout=TIMEOUT)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            await stop(proc)
            if isinstance(exc, asyncio.CancelledError):
                raise
            return "Installation timed out. Check that the game drive is mounted."
        if proc.returncode:
            lines = stderr.decode(errors="replace").strip().splitlines()
            return lines[-1][:400] if lines else "The installer exited without completing."
        return ""
