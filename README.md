# Gravel Native

An unofficial Vulkan renderer for the **native Linux version** of [Gravel](https://store.steampowered.com/app/558260/) on Steam. It replaces the game's OpenGL drawing and adds FSR 3, FSR 4, frame generation, CORTAO and ray-traced ambient occlusion to the game's own Video Options.

You need your own copy of the game from Steam, installed as the Linux version. This project is not connected to the game's developer or publisher. It contains no game files and doesn't change the original ones.

## Is it for you?

**It has been tested on one graphics card: a Radeon RX 7900 XTX with Mesa RADV.** NVIDIA, Intel and the Steam Deck are untested. So are rain, night and tracks other than Blue Paradise. It may not start there, or the picture may be wrong. [Going back](#go-back-to-the-stock-game) takes one step.

One race at Blue Paradise by day, 4K, no FPS cap, on that card:

| | FPS |
|---|---|
| Stock game, OpenGL | 142, with freezes of half a second |
| Gravel Native | 157–161 |
| with FSR 3 Quality | 168 |
| with FSR 3 Performance | 177 |
| with FSR 4 Quality | 160 |
| with Ray Traced ambient occlusion and contact shadows | 133 |

## What you need

- 64-bit Linux with glibc 2.38 or newer and Python 3.10 or newer
- A Vulkan driver. The added graphics options need Vulkan 1.3
- 2.5 GB of free space on the game's drive. 1.8 GB of it stays in use

## Install

1. In Steam, install the Linux version of Gravel. Don't force Proton under **Properties → Compatibility**. Close the game.
2. Download **[Gravel-Native-Installer-x86_64.AppImage](https://github.com/sergen213/gravel-native/releases/latest/download/Gravel-Native-Installer-x86_64.AppImage)**. On a Steam Deck, use Desktop Mode.
3. Right-click the file, open **Properties → Permissions**, allow it to run, then open it.
4. Check the game folder and select **Install**. If the folder is wrong, select **Browse…** and choose the one that contains `gravel.run` and `gravel.x86_64`.
5. Wait while the game's shaders are converted. This takes about a minute on a fast PC and can take ten on a slow one.
6. Select **Copy**. In Steam, open **Gravel → Properties → General → Launch Options** and paste:

   ```sh
   ./gravel-native/run %command%
   ```

   If you already have launch options, save them first.
7. Start the game from Steam.

Everything is in one new folder, `gravel-native`, inside the game folder.

### With Decky Loader

This installs the same files from Gaming Mode. It is not in the Decky store and has not been tried on a Steam Deck.

1. Close the game.
2. In Decky's developer settings, install **[Gravel-Native-Decky.zip](https://github.com/sergen213/gravel-native/releases/latest/download/Gravel-Native-Decky.zip)**.
3. Open **Quick Access → Decky → Gravel Native** and turn on **Use Gravel Native**. Keep the Deck awake until it is done, which can take several minutes. The plugin sets the launch option for you.

Turn the switch off before you remove the plugin. That restores your launch options.

## Options

They are in the game's **Video Options**, as new choices in rows you already know:

| Row | New choices |
|---|---|
| Antialias | **FSR 3**, **FSR 4** or **FSR 4 Lite**, each as **Native AA** (all pixels), **Quality** (67% of width and height), **Balanced** (59%) or **Performance** (50%) |
| Ambient occlusion | **CORTAO**, or **Ray Traced**, which also adds contact shadows of the sun |
| FPS | **Frame Generation 2x** or **3x**. Both remove the cap and turn on AMD Anti-Lag 2 |

If your card can't do FSR 4, FSR 3 is used. Other features that your card can't do stay off.

## Updates

The launcher looks for a new version on GitHub at most once a day, in the background, when you play. It only accepts versions signed with this project's key and installs them at the next start. If the shaders have to be converted again, you see a small window with the progress. Cancelling it starts the version you have.

To turn this off, use `GRAVEL_AUTO_UPDATE=0 ./gravel-native/run %command%`.

## Go back to the stock game

Clear the Steam launch option. That is all: the original files were never changed.

To free the space as well, delete the `gravel-native` folder inside the game folder.

## Known limits

- The smoothness of Frame Generation above 60 Hz has not been measured. Generated images are not rendered ones: they don't make the game react faster.
- It works with exactly one version of the game. After a game update, Gravel Native needs an update too.
- Sky, clouds and rain are a replacement for a Windows-only part of the game. They can look different from OpenGL.
- Below Native AA, fine detail is weaker than in games made for FSR.
- Ray tracing only knows solid objects. Plants, spectators and anything with cut-out holes keep the game's own shading. It needs about 0.6 GB more video memory at 4K.

## If something is wrong

- **The game looks as before, without new options:** check the launch option, and that Proton is not forced. Start Steam from a terminal and look for lines with `[Gravel]` or `Gravel Vulkan`.
- **Crashes or a wrong picture with an added option:** choose the game's own setting in that row. To start without any of them, use `GRAVEL_ENHANCE=0 ./gravel-native/run %command%`.
- **Missing files:** open the installer again and select **Reinstall**.

Please report problems with your graphics card, driver version, track and those lines.

## Build from source

1. Clone this repository.
2. Run the commands in the comment at the top of [`enhance/CMakeLists.txt`](enhance/CMakeLists.txt). They fetch every source at its exact version and build the renderer and the shader converter. The comment also names the packages you need.
3. For the installer, also install Qt 6.4 or newer with its Wayland and XCB plugins, OpenSSL 3 with development files, `linuxdeploy` and `appimagetool`. Then, inside `gravel-native`:

   ```sh
   cmake -S installer -B build/installer -DCMAKE_BUILD_TYPE=Release
   cmake --build build/installer -j4
   QT_QPA_PLATFORM=offscreen ctest --test-dir build/installer --output-on-failure
   bash installer/package.sh build/installer
   ```

   The AppImage and its checksum are then in `build/installer/`. It needs at least the glibc of the system you build on.
4. For the Decky plugin, with Node 22.18 or newer, pnpm and Python 3.11 or newer, inside `gravel-native/decky`:

   ```sh
   pnpm install --frozen-lockfile --ignore-scripts
   pnpm test
   pnpm run zip ../build/installer/Gravel-Native-Installer-x86_64.AppImage
   ```

Don't build inside an installed `gravel-native` folder. The installer and the updates refuse to touch a folder with `.git` or `Makefile` in it.

[How the engine works and what was fixed](docs/engine.md) · [Changelog](CHANGELOG.md)

## Contributing

Improvements are welcome here, as pull requests to this repository. Please don't publish your own version. [CONTRIBUTING.md](CONTRIBUTING.md) explains how.

## Licence

Source-available, all rights reserved. You may use Gravel Native for free, read its code, and fork it to prepare pull requests. You may not sell it, use it commercially, or publish copies or versions of your own. The [LICENSE](LICENSE) has the exact terms.

## Credits and third-party licences

| Project | Used for | Licence |
|---|---|---|
| [AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) | FSR 3, FSR 4 models and shaders, frame generation | MIT |
| [fsr4up-vk](https://github.com/auz466/fsr4up-vk) | FSR 4 on Vulkan, unofficial | MIT |
| [CORTAO](https://github.com/theagentd/CORTAO) by Daniel Isheden | Ambient occlusion | MIT |
| [volk](https://github.com/zeux/volk) | Loading Vulkan | MIT |
| [vkd3d-shader](https://gitlab.winehq.org/wine/vkd3d) 2.1 | Converting shaders at installation. Not used by the running game | LGPL 2.1 or later |
| [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | Checking the converted shaders | Apache 2.0 |
| [Qt](https://www.qt.io/) 6 | The installer's window | LGPL 3 |

Gravel and its files belong to their owners.
