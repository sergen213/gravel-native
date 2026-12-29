# How Gravel's engine works, and what the bridge fixes

For developers. Players only need the [README](../README.md).

Everything here was observed with the Linux build of Steam app 558260 whose `gravel.x86_64` has the checksum in [`run`](../run), on a Radeon RX 7900 XTX with Mesa RADV or on Mesa's software Vulkan. Addresses belong to exactly that build.

## The parts

- Gravel is Unreal Engine 4.17.2. The Linux version is the Windows program inside eON, which translates Direct3D 11 to OpenGL. `gravel.x86_64` is eON's host, `gravel.vpfs` holds the Windows program.
- The Windows program still contains UE's own Vulkan renderer (VulkanRHI). `run` starts the game with `-vulkan`, which selects it.
- `gravel-vulkan.so` is preloaded. It adds a `vulkan-1.dll` to eON's list of built-in Windows libraries, so UE's calls go directly to the Linux Vulkan driver. This is the *bridge*. It converts the calling convention, turns window handles into X11 windows, and corrects what follows below.
- `gravel-enhance.so` holds the upscalers, frame generation, Anti-Lag 2, CORTAO and ray tracing. The bridge loads it from its own folder. With `GRAVEL_ENHANCE=0` it is never loaded.
- The game ships only Direct3D shaders. The converter makes SPIR-V from the installed copy, once, on the player's computer. It uses vkd3d-shader and SPIRV-Tools. Neither is loaded by the game.
- No Direct3D translation, Wine or Proton runs with the game.

### Source files

| Files | What they do |
|---|---|
| `eon.cpp` | Registers Vulkan in eON, and native reader/writer locks |
| `vulkan.cpp`, `exports.py` | Instance, device, surface; entry points generated from `vk.xml` |
| `presentation.inc`, `timestamps.inc` | Presentation, viewports, the frame timer |
| `ring.inc`, `uniforms.inc` | The constant buffer |
| `depth.inc`, `targets.inc`, `cubes.inc`, `particles.inc`, `blur.inc`, `compute.inc`, `mips.inc`, `readback.inc`, `race_sample.inc`, `storage.inc`, `stages.inc`, `vertex.inc`, `winding.inc` | One correction each, explained at the top of the file |
| `options.inc`, `frame.inc` | The menu's choices, and where in a frame each enhancement goes |
| `weather*.cpp`, `weather.*`, `weather_bridge.inc` | Sky, clouds and rain |
| `enhance/` | The enhancements, one folder for each |
| `cook.py`, `shaders.py`, `library.py`, `global_cache.py`, `materials.py`, `material_pak.py`, `compile.cpp` | The shader converter |
| `menu_fx.py`, `menu_options.py` | The two small menu patches |
| `sky_*.py` | Read the installed sky sequences and effects, for checks |

## The converted files

The converter never changes the game. It writes five files into `gravel-native/game/`. Everything else in that folder is a link to the game.

| File | Content |
|---|---|
| `Engine/GlobalShaderCache-SF_VULKAN_SM5.bin` | UE's 1,116 global shaders |
| `gravel/Content/ShaderArchive-SF_VULKAN_SM5.ushaderbytecode` | The shader archive, 41,072 validated SPIR-V modules in a full conversion |
| `pakchunk0-WindowsNoEditor_1_P.pak` | 6,304 material packages, pointed at the new shaders |
| `pakchunk0-WindowsNoEditor_2_P.pak` | The menu background, so that two fire emitters stay on |
| `pakchunk0-WindowsNoEditor_3_P.pak` | The graphics menu with the new choices |

The pak files are in `gravel/Content/Paks/`. UE loads them after the game's own, and files in them win.

What the format needs:

- The platform number is 20 for SF_VULKAN_SM5. It has to change in the containing material map as well as in every shader and resource.
- Uniform copy records are nine bytes (`<HBBBHH>`), not ten.
- UE looks samplers up by the number of textures. Pairs of tokens that repeat an existing entry fill the gap without losing a binding. Compute checks the length separately.
- Bindings use the indices of the compiled descriptors, not Direct3D registers.

## Corrections to UE's Vulkan renderer

UE 4.17's Vulkan renderer was never finished for this game. The driver often forgives it, but not always.

### Constant buffer: the race freeze

UE writes the constants of every draw into an 8 MiB ring and starts over without asking whether the graphics card still reads the old ones. In a race that ended in a freeze. `ring.inc` makes the ring 64 MiB and waits before a block is used again. If the uploader's code is not the known one, `uniforms.inc` copies every block instead: slower, but safe.

### A lock that never opened

The game's two threads could both wait for the lock of UE's pipeline cache, in the title or the intro. This is how eON's version of the lock behaves. `eon.cpp` replaces it with a native reader/writer lock.

### Front faces

The shaders come from Direct3D 11, where UE's front faces are counter-clockwise. VulkanRHI 4.17 declares clockwise ones and exchanges the cull and stencil sides, so `SV_IsFrontFace` arrives inverted. Two-sided materials such as palms and the crowd got negated normals, and leaves only 12% of the direct sunlight. `winding.inc` exchanges all three back when a pipeline is created. The shaders need no change.

### Particles

UE declares 16 bytes per sprite corner as the instance stride. That is right for four corners only. With eight, the draw skips every other particle and reads past the last one. `vertex.inc` corrects the stride.

### Upside-down picture

The shaders keep Direct3D's direction of Y. Viewports get a negative height, and their Y moves to match.

### Layouts and dependencies

Several passes read what they are writing, or read it without the barrier that makes it visible: decals and distortion (depth), the last blur step of the interface, reflection cubes, the particle simulation, streamed textures, the velocity and histogram targets, and the water trail in the first race frame. Each has its own small file.

63 shadow passes of 6144×2048 that draw nothing are replaced by the dependency they stand for. The depth stays identical, and they take 0.9 instead of 6.6 µs.

### Presentation

- UE stops with a fatal error when a presented image is reported as *suboptimal*, which is normal during a resize. The bridge reports success for that case only.
- While the career intro film is open and gets frames, presentation follows its 30 images per second.
- After a lost device the bridge returns the error and does not wait for another image.

## Weather

The game's sky, clouds and rain come from trueSKY, a Windows plugin with renderers for Direct3D 11 and 12 only. Without one it crashes at its first frame. Its own effects are not part of UE's shader archive.

With `GRAVEL_WEATHER=1`, which `run` sets, the bridge answers the plugin's sequence, time, light and render calls itself:

- UE hands over the original sequence of the track as text. `weather_timeline.cpp` reads its keys: 67 sequences in 18 track folders. Repeated times and times above 1 are kept.
- The time comes from the game, not from the event database.
- `weather_pass.cpp` draws the sky before translucent objects and the rain after them. It looks up the scene's color and depth at the call, because the last changed image can be a scratch texture.
- Rain and wet ground are separate controls in UE.

This is an approximation, not trueSKY. The main cloud layer drives the sky, the separate 2D layer does not. How the sky lights reflections and how fast the wind moves have not been compared with the original.

## Graphics menu

The menu reads its choices from data tables. `menu_options.py` adds rows to them. Each choice runs console commands:

| Menu row | New choices | Console variables |
|---|---|---|
| Antialias | FSR 3, FSR 4 or FSR 4 Lite, each as Native AA (100%), Quality (66.66%), Balanced (58.8%) or Performance (50%) | `r.ScreenPercentage`, `gravel.Upscaler` |
| Ambient occlusion | CORTAO | `gravel.AmbientOcclusion 1` |
| | Ray Traced, with contact shadows of the sun | `gravel.AmbientOcclusion 2`, `gravel.RayTracedShadows 1` |
| FPS | Frame Generation 2x or 3x, with Anti-Lag 2 and without a cap | `gravel.FrameGeneration`, `gravel.AntiLag` |

- `options.inc` registers the `gravel.*` variables with the function UE uses itself, after checking its code. If that differs, the game runs without the enhancements.
- 66.66 and not 66.67: UE rounds up, then to a multiple of 4. At 4K the larger number gives 2564×1444 instead of 2560×1440.
- Ambient occlusion shares its table with shadows, motion blur and reflections. The patch gives it a copy of its own.
- The stock game does not know the saved names. It then shows the first choice and keeps its own default.

### Switches for tests

They win over the menu. `0` turns the feature off.

| Variable | Values |
|---|---|
| `GRAVEL_SCALER` | `fsr3`, `fsr4`, `fsr4lite`. The render size still comes from the menu |
| `GRAVEL_FG` | `2`, `3` |
| `GRAVEL_ANTILAG` | `1` |
| `GRAVEL_AO` | `cortao`, `rays` |
| `GRAVEL_RAY_SHADOWS` | `1` |
| `GRAVEL_RAYS` | `1` builds the ray scene even if nothing uses it, `check` also compares it with UE's depth, `0` makes a device without ray tracing |
| `GRAVEL_ENHANCE` | `0`: `gravel-enhance.so` is not loaded |
| `GRAVEL_LATENCY_LOG` | `1`: one line a second about input and presentation |
| `GRAVEL_PROFILE` | `1`: how much of the constant ring is used, and the GPU time of the ray scene |

The log goes to standard error with `[Gravel]` in front. `Options:` says what is active. Upscaling and frame generation need the line `Found UE's temporal AA` first. A feature that fails switches itself off with one line, and the game's own effect returns.

## Where the enhancements go

`frame.inc` recognizes UE's passes by hashes of the converted shaders. **After a change to the converter the hashes must be updated.** The log says so when no temporal anti-aliasing shader was seen in 3,600 frames.

- **Upscaling at 100%** takes the place of UE's temporal anti-aliasing.
- **Upscaling below 100%** happens after post-processing, because UE 4.17 cannot do it earlier. Bloom, motion blur and reflections then see a picture without anti-aliasing, and fine detail is weaker than in newer engines. Textures get a sharper mip level to match.
- **FSR 4** falls back to FSR 3 when the device lacks what it needs.
- **Frame generation** gives UE three images of its own instead of the swapchain's, and presents from a second thread. It pauses in the intro film. With everything off, the picture still takes one extra full-screen copy, so that generation can be switched on without a new swapchain. `GRAVEL_ENHANCE=0` avoids the copy.
- **Ray tracing** builds a scene from the solid objects UE draws in its base pass. Foliage, spectators and everything with cut-out holes are not in it: they keep the game's own occlusion and cast no traced contact shadow. Reflections and global illumination are not possible this way, because the bridge does not know the material that a ray hits.
- The ray scene holds about 0.6 GB of video memory at 4K while it is on. After switching it on, objects join it over the first second.

## A difference from OpenGL that is not a fault

The sand before the Blue Paradise start arch looks smoother than in the stock game. Stock OpenGL adds the skid mark decal to normal, material and color without fading what is below. Vulkan blends it the way the material asks for. Shader, constants and textures are the same on both sides.

## Checks

- **Compiler:** the functions UE calls use the Windows calling convention (`ms_abi`). GCC 13 wrongly assumes there that a thread-local lookup keeps `rdi` and `rsi`. That locked a mutex at a random address and stopped the game. The `TLS` flag in the `Makefile` avoids the lookup. Test the build of the release container in the game, not only a build made on a newer system.

Run in the repository. None of these start the game.

```sh
make build/compile build/timeline-check.so
GRAVEL_GAME=/path/to/Gravel python3 -m unittest test_menu test_sky test_shaders check_timeline
```

These read an installed game and need no graphics card. The next ones need one with Vulkan 1.3 and the Khronos validation layer:

```sh
make build/check build/check_frame enhance
build/check
build/check_frame fsr3
```

`check_frame` records frames the way UE does. Its modes are at the top of `check_frame.cpp`. `cmake --build build/enhance` builds the checks of each enhancement.
