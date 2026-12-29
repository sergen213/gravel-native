"""Check installed trueSKY effect passes against the offline Vulkan compiler."""
from typing import NamedTuple

from cook import compile_modules
from shaders import GAME, U32
from sky_passes import parse_effect

EFFECTS = GAME / 'Engine/Plugins/TrueSkyPlugin/shaderbin/Win64'
# Dedicated sets for the effect stages. Set zero uses UE vertex semantic remapping;
# keep trueSKY's POSITION and TEXCOORD registers intact, unlike UE ATTRIBUTE<n>.
_SETS = {5: 0, 1: 1, 0: 2}
# RDEF input type -> compiler register file (b, t, s, u).
_RESOURCE = {0: 2, 2: 0, 3: 3, 4: 1, 5: 0, 6: 1}


class Module(NamedTuple):
    descriptor_set: int
    bindings: dict[str, tuple[int, int]]  # name -> binding, Vulkan descriptor type
    spirv: bytes


def convert_effect(data, effect):
    """Return validated modules keyed by FX11 bytecode offset, without writing game data."""
    stages = {}
    for _, _, shaders in effect.passes:
        for stage, offset in shaders.items():
            if stage not in _SETS or stages.setdefault(offset, stage) != stage:
                raise ValueError(f'Invalid stage at {offset}')
    view = memoryview(data)
    records = ((_SETS[stage], view[pos:pos + U32.unpack_from(data, pos + 24)[0]])
               for pos, stage in stages.items())
    result = {}
    for (offset, stage), (rows, spirv) in zip(stages.items(), compile_modules(records), strict=True):
        registers = {row[:2]: (i, row[4]) for i, row in enumerate(rows)}
        named = {}
        for name, resource in effect.bindings[offset].items():
            key = (_RESOURCE.get(resource.kind), resource.slot)
            if key not in registers:
                raise ValueError(f'Unmatched {name} at {offset}: {resource}')
            named[name] = registers.pop(key)
        if registers or len(named) != len(rows):
            raise ValueError(f'Unmatched shader bindings at {offset}: {registers}')
        result[offset] = Module(_SETS[stage], named, spirv)
    return result


if __name__ == '__main__':
    files = sorted(EFFECTS.glob('*.fxo'))
    if not files:
        raise SystemExit('No installed trueSKY effects')
    graphics = compute = modules = bindings = 0
    for path in files:
        data = path.read_bytes()
        effect = parse_effect(data)
        converted = convert_effect(data, effect)
        for _, _, stages in effect.passes:
            if 5 in stages:
                compute += 1
            else:
                graphics += 1
        modules += len(converted)
        bindings += sum(len(m.bindings) for m in converted.values())
    print(f'{len(files)} effects, {graphics} graphics and {compute} compute passes, '
          f'{modules} validated shader records, {bindings} matched bindings')
