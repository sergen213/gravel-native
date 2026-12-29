"""Read the installed trueSKY sequences without exporting or resampling them."""
import json
import math
import re
from struct import Struct, error

from material_pak import _packages, _read
from materials import _EXPORT, _FNAME, _SUMMARY, _string_end
from shaders import U32, read_pak

_ARRAY = Struct('<QQIIQBI')  # property, type, size, index, inner type, GUID flag, count
_ANIMATED = ('cloud2DKeyframer', 'cloudKeyframer', 'skyKeyframer')


def _sequence_text(data):
    if data[:8] != b'\xc1\x83\x2a\x9e\xf9\xff\xff\xff' or U32.unpack_from(data, 20)[0]:
        raise ValueError('Expected a Gravel sequence package')
    total, = U32.unpack_from(data, 24)
    summary = _string_end(data, 28, len(data))
    count, pos, ne, exports, ni, imports, depends = _SUMMARY.unpack_from(data, summary)
    if (ne != 1 or ni < 1 or not summary + _SUMMARY.size <= pos < imports <= total < len(data)
            or imports + 28 * ni != exports or exports + 104 != depends or depends > total):
        raise ValueError('Invalid sequence package tables')
    names = []
    for _ in range(count):
        end = _string_end(data, pos, imports - 4)
        names.append(data[pos + 4:end - 1])
        pos = end + 4  # two name hashes

    cls, size, start = _EXPORT.unpack_from(data, exports)
    if not -ni <= cls < 0 or start != total or start + size + 4 != len(data):
        raise ValueError('Invalid sequence export')
    class_name, = _FNAME.unpack_from(data, imports + 28 * (-cls - 1) + 20)
    prop, kind, span, index, inner, guid, count = _ARRAY.unpack_from(data, start)
    begin = start + _ARRAY.size
    end = begin + count
    if (names[class_name] != b'TrueSkySequenceAsset' or names[prop] != b'SequenceText'
            or names[kind] != b'ArrayProperty' or names[inner] != b'ByteProperty'
            or index or guid or span != count + 4 or not count or end + 16 != len(data)
            or data[end - 1] or names[_FNAME.unpack_from(data, end)[0]] != b'None'
            or data[end + 8:] != b'\0\0\0\0\xc1\x83\x2a\x9e'):
        raise ValueError('Invalid SequenceText byte array')
    return data[begin:end - 1].decode('ascii')


def _object(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError('Duplicate trueSKY field')
    return fields


def parse_sequence(data):
    """Decode one cooked .uasset. Keep quoted values, key order and nested masks intact."""
    try:
        text = _sequence_text(data)
    except (error, IndexError) as exc:
        raise ValueError('Invalid sequence package') from exc
    # SequenceText omits the outer braces and separates members and objects by newlines.
    body = re.sub(r'(?<=["}\]])\n\s*(?=["{])', ',', text)
    sequence = json.loads('{' + body + '}', object_pairs_hook=_object)
    if not all(isinstance(sequence.get(name), dict) for name in (*_ANIMATED, 'seaKeyframer')):
        raise ValueError('Missing or invalid trueSKY keyframer')
    for name in _ANIMATED:
        keys = sequence[name].get('keyframes')
        if not isinstance(keys, list) or (not keys and name != 'cloud2DKeyframer'):
            raise ValueError(f'Invalid {name} keyframes')
        for key in keys:
            if not isinstance(key, dict) or not isinstance(key.get('time'), str) or not math.isfinite(float(key['time'])):
                raise ValueError(f'Invalid {name} key time')
    return sequence


def load_sequence(path, name):
    """Read a single sequence by PAK path and exact entry name relative to its mount."""
    return parse_sequence(read_pak(path, name))


def sequences():
    """Yield (mounted package name, sequence) in shipped patch-before-base order."""
    for name, pak, header in _packages():
        if b'/trueskysequence/trueskyasset' in name.lower():
            yield name.decode('ascii'), parse_sequence(_read(pak, header))
