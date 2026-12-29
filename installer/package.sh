#!/usr/bin/env bash
# Usage: bash installer/package.sh <installer build directory>
# Build the bridge, the enhancements and the converter into build/ first, as described at the top of enhance/CMakeLists.txt.
set -euo pipefail
src=$(cd -- "$(dirname -- "$0")" && pwd)
repo=${src%/*}
deps=$repo/../deps
build=$(cd -- "${1:?Pass the installer build directory}" && pwd)
appdir=$(mktemp -d "$build/AppDir.XXXXXXXX")
trap 'rm -rf -- "$appdir"' EXIT
export APPIMAGE_EXTRACT_AND_RUN=1
name=Gravel-Native-Installer-x86_64.AppImage
cmake --install "$build" --prefix "$appdir" --strip
cd "$appdir"

# An allowlist: the folders around these files hold test programs and more.
payload=usr/share/gravel-native
libs=build/compiler/usr/lib
install -Dm755 -t "$payload" "$repo/run"
install -Dm755 -s -t "$payload" "$repo/build/gravel-vulkan.so" "$repo/build/gravel-enhance.so"
install -Dm755 -s -t "$payload/cook/build" "$repo/build/compile"
install -Dm755 -s -t "$payload/cook/$libs" "$repo/$libs/libvkd3d-shader.so.1" "$repo/$libs/libSPIRV-Tools-shared.so"
install -Dm644 -t "$payload" "$src/release-public.pem"
export PYTHONDONTWRITEBYTECODE=1
# The converter itself knows its files. Its program is built, the source stays here.
converter=$(cd "$repo" && python3 -c 'import prepare; print(*(name for name in prepare.SOURCES if name.endswith(".py")))')
for file in $converter; do
    install -Dm644 -t "$payload/cook" "$repo/$file"
done
python3 "$repo/prepare.py" --id > "$payload/cook/cook-id"
sums=$(cd "$payload" && find . -type f -printf '%P\0' | sort -z | xargs -0 sha256sum)
printf '%s\n' "$sums" > "$payload/SHA256SUMS"

doc=usr/share/doc
install -Dm644 -t $doc/gravel-native "$repo/LICENSE"
install -Dm644 -t $doc/fidelityfx "$deps/etiyami/third_party/fidelityfx-sdk/LICENSE.txt"
install -Dm644 -t $doc/fsr4up-vk "$deps"/fsr4up-vk/{LICENSE,THIRD_PARTY_NOTICES.md}
install -Dm644 -t $doc/cortao "$deps/openunderworld/third_party/cortao/LICENSE"
install -Dm644 -t $doc/volk "$deps/volk/LICENSE.md"
install -Dm644 -t $doc/spirv-tools "$deps/SPIRV-Tools/LICENSE"
# LGPL: which source the library is from and how to build a replacement.
install -Dm644 -t $doc/vkd3d "$deps"/vkd3d-2.1/{COPYING,LICENSE,AUTHORS}
{
    echo 'libvkd3d-shader.so.1 is built from the unchanged source of vkd3d 2.1 with the commands below.'
    sed -n '/^cmake_minimum_required/q; s/^# \{0,1\}//p' "$repo/enhance/CMakeLists.txt"
} > $doc/vkd3d/SOURCE.txt

plugins=$(qmake6 -query QT_INSTALL_PLUGINS)
for lib in "$plugins"/platforms/libq{xcb,wayland*}.so "$plugins"/wayland-shell-integration/libxdg-shell.so \
           "$plugins"/wayland-decoration-client/*.so "$plugins"/wayland-graphics-integration-client/libqt-plugin-wayland-egl.so \
           "$plugins"/tls/libqopensslbackend.so; do
    [[ -f $lib ]] || continue
    install -Dm755 "$lib" "usr/lib/qt6/plugins/${lib#"$plugins"/}"
done
plugins=usr/lib/qt6/plugins
if [[ ! -f $plugins/platforms/libqxcb.so || ! -f $plugins/tls/libqopensslbackend.so ]] ||
   ! compgen -G "$plugins/platforms/libqwayland*.so" >/dev/null; then
    echo 'Missing Qt XCB, Wayland or OpenSSL plugin.' >&2
    exit 1
fi
printf '[Paths]\nPrefix = ..\nPlugins = lib/qt6/plugins\n' > usr/bin/qt.conf
# The payload runs with the player's own libraries, not with the installer's Qt library path.
NO_STRIP=1 linuxdeploy --appdir "$appdir" --deploy-deps-only "$appdir/usr/bin" \
    --deploy-deps-only "$appdir/$plugins" --exclude-library 'libstdc++*' --exclude-library 'libgcc_s*' \
    --desktop-file usr/share/applications/gravel-native.desktop \
    --icon-file usr/share/icons/hicolor/256x256/apps/gravel-native.png --custom-apprun "$src/AppRun"
(cd "$payload" && sha256sum --check --quiet SHA256SUMS)

# Include the build distribution's notices for the shared libraries in the AppImage.
if command -v dpkg-query >/dev/null; then
    for lib in usr/lib/*.so*; do
        pkg=$(dpkg-query -S "*/${lib##*/}" 2>/dev/null | sed -n '1s/:.*//p' || true)
        if [[ -n $pkg && -f /usr/share/doc/$pkg/copyright ]]; then
            install -Dm644 "/usr/share/doc/$pkg/copyright" "usr/share/doc/$pkg/copyright"
        fi
    done
    install -Dm644 /usr/share/common-licenses/{LGPL-2.1,LGPL-3,GPL-3,Apache-2.0} -t usr/share/common-licenses
fi
cd "$build"
runtime=()
if [[ -n ${APPIMAGE_RUNTIME:-} ]]; then runtime=(--runtime-file "$APPIMAGE_RUNTIME"); fi
# Every megabyte costs players with a slow line their update: a download may take five minutes.
squash=()
for option in -b 1M -Xcompression-level 22; do squash+=(--mksquashfs-opt "$option"); done
ARCH=x86_64 appimagetool --no-appstream "${runtime[@]}" "${squash[@]}" "$appdir" "$name"
sha256sum "$name" > "$name.sha256"
printf 'Installer: %s/%s\n' "$build" "$name"
