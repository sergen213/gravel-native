#!/usr/bin/env bash
# The launch script with fake game files: what is started, with which arguments, and what happens when something is missing.
set -euo pipefail
run=$(cd -- "$(dirname -- "$0")/.." && pwd)/run
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
root="$temp/My Games #1/Gravel"
mod="$root/gravel-native"
paks="$mod/game/gravel/Content/Paks"
mkdir -p "$mod/build" "$mod/game/Engine" "$paks"

fail() { echo "FAILED: $*" >&2; exit 1; }
is() { [[ $2 == "$3" ]] || fail "$1: expected '$3', got '$2'"; }

cat > "$root/gravel.x86_64" <<'EOF'
#!/bin/bash
printf 'native|%s|%s|%s' "$PWD" "${LD_PRELOAD-}" "${SDL_VIDEODRIVER-}"; printf '|%s' "$@"
EOF
cat > "$root/gravel.run" <<'EOF'
#!/bin/bash
printf 'stock|%s|%s' "$PWD" "${LD_PRELOAD-}"; printf '|%s' "$@"
EOF
cat > "$temp/hud wrapper" <<'EOF'
#!/bin/bash
printf 'hud|'
exec "$@"
EOF
installer="$mod/Gravel-Native-Installer-x86_64.AppImage"
cat > "$installer" <<EOF
#!/bin/bash
printf '%s|%s|%s\n' "\$*" "\$LD_PRELOAD" "\$LD_LIBRARY_PATH" >> "$temp/installer.log"
exit 1
EOF
hash=$(sha256sum < "$root/gravel.x86_64")
sed "s/^supported=.*/supported=${hash%% *}/" "$run" > "$mod/run"
chmod +x "$root"/gravel.* "$temp/hud wrapper" "$installer" "$mod/run"
cp "$root/gravel.x86_64" "$mod/game/"
for file in "$mod/build/gravel-"{vulkan,enhance}.so "$mod/game/Engine/GlobalShaderCache-SF_VULKAN_SM5.bin" \
            "$mod/game/gravel/Content/ShaderArchive-SF_VULKAN_SM5.ushaderbytecode" \
            "$paks/pakchunk0-WindowsNoEditor_"{1,2,3}_P.pak; do
    echo fake > "$file"
done

cd "$root"
unset LD_PRELOAD LD_LIBRARY_PATH SDL_VIDEODRIVER GRAVEL_ENHANCE
export GRAVEL_AUTO_UPDATE=0
start() { ./gravel-native/run "$@" 2> "$temp/errors"; }
# shellcheck disable=SC2016
own='$ORIGIN/../build/gravel-vulkan.so'

is 'plain start' "$(start "$root/gravel.run" -windowed 'two words')" "native|$mod/game|$own|x11|-vulkan|-windowed|two words"
is 'wrappers around the game' "$(start "$temp/hud wrapper" env "$root/gravel.run" 'a b')" "hud|native|$mod/game|$own|x11|-vulkan|a b"
is 'wrapper around the script' "$("$temp/hud wrapper" ./gravel-native/run "$root/gravel.x86_64" 2>/dev/null)" "hud|native|$mod/game|$own|x11|-vulkan"
is 'other preloads' "$(start env LD_PRELOAD=/overlay.so "$root/gravel.run")" "native|$mod/game|$own:/overlay.so|x11|-vulkan"

mv "$mod/build/gravel-enhance.so" "$temp/"
is 'missing file' "$(start "$temp/hud wrapper" "$root/gravel.run" 'a b')" "hud|stock|$root||a b"
grep -q 'gravel-native/build/gravel-enhance.so' "$temp/errors" || fail 'the missing file is not named'
is 'without the enhancements' "$(GRAVEL_ENHANCE=0 start "$root/gravel.run")" "native|$mod/game|$own|x11|-vulkan"
mv "$temp/gravel-enhance.so" "$mod/build/"

echo '# updated by Steam' >> "$root/gravel.x86_64"
is 'updated game' "$(start "$root/gravel.run" x)" "stock|$root||x"
grep -q 'not supported' "$temp/errors" || fail 'the reason is not given'
cp "$root/gravel.x86_64" "$mod/game/"
is 'updated game, copied' "$(start "$root/gravel.run" x)" "stock|$root||x"
is 'another command' "$(start printf '%s-' a 'b c')" 'a-b c-'
! start || fail 'a start without a command succeeds'

# Updates: a failing installer never stops the game.
[[ ! -e $temp/installer.log ]] || fail 'GRAVEL_AUTO_UPDATE=0 is ignored'
unset GRAVEL_AUTO_UPDATE
called() {
    rm -f "$temp/installer.log"
    is 'start with updates' "$(LD_PRELOAD='' LD_LIBRARY_PATH=/steam start "$temp/hud wrapper" "$root/gravel.run" x)" "hud|stock|$root||x"
    for _ in {1..50}; do [[ $1 && ! -s $temp/installer.log ]] || break; sleep 0.1; done
    is 'installer call' "$(cat "$temp/installer.log" 2>/dev/null)" "$1"
}
called '--check||'
touch "$mod/.last-check"
called ''
touch -d '2 days ago' "$mod/.last-check"
called '--check||'
touch "$mod/.update-ready"
called '--apply||'
for name in .git Makefile; do
    touch "$mod/$name"
    called ''
    rm "$mod/$name"
done
echo 'All launch checks passed.'
