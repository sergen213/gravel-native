"""Feed Gravel's uncooked shader library to cook.convert in archive order."""
from shaders import PAKS, split_shader

BASE = PAKS / 'pakchunk0-WindowsNoEditor.pak'


def material_batches(data, entries, cooked, *, batch_size=128):
    """Feed patch before base, skipping globals and already overridden shaders."""
    if batch_size < 1:
        raise ValueError('Expected a positive batch size')
    sources = {}
    raw_bytes = 0
    for key, entry in entries.items():
        if key in cooked:
            continue
        if sources and (len(sources) >= batch_size or raw_bytes + entry[3] > 16 << 20):
            yield sources
            sources = {}
            raw_bytes = 0
        sources[key] = entry[0], split_shader(data, entry)
        raw_bytes += entry[3]
    if sources:
        yield sources
