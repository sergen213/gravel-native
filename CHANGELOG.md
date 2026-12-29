# Changelog

## 0.1.0 (2026-12-29)

First release.

### Added

- Gravel's Linux version draws with Vulkan instead of OpenGL. The shaders are converted on your computer from your own copy of the game.
- **Antialias → FSR 3, FSR 4 and FSR 4 Lite**, each as Native AA, Quality, Balanced or Performance.
- **Ambient occlusion → CORTAO**, and **Ray Traced** with contact shadows of the sun.
- **FPS → Frame Generation 2x and 3x**. Both turn on AMD Anti-Lag 2.
- An installer that finds the game, prepares it, shows the Steam launch command and updates itself.
- A plugin for Decky Loader.

### Known limits

- Tested on one graphics card only, a Radeon RX 7900 XTX with Mesa RADV. NVIDIA, Intel and the Steam Deck are untested.
- Races were measured on Blue Paradise by day. Other tracks, rain and night are untested.
- Sky, clouds and rain are drawn by a replacement and can look different from the OpenGL version.
