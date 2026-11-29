"""Per-model values the functional harness applies to a server command.

A model's weights decide how much state a session holds and how large one of
its checkpoints is. Those decide how many sessions leave the cache room to
keep checkpoints, and how large a RAM budget the pressure suites need, so they
belong with the model rather than in a flag every caller has to remember.

Values are declared against the GGUF `general.architecture`, which every
quantization and shard of a model shares, and are applied only where the
server command does not already state the flag. The command recorded in the
report shows whatever was applied.
"""

import struct
from pathlib import Path

# What each architecture needs on a 128 GiB host, when the caller states
# nothing. A model absent here keeps the harness defaults: four sessions, and
# no RAM budget unless a suite requires one.
DEFAULTS = {
    # Laguna S 2.1 holds about 2.5 GiB of live state per session at 32768
    # tokens and one checkpoint is most of a gigabyte. Four sessions fill the
    # cache budget, every capture is refused with reason=byte_capacity, and the
    # cache suites then report misses that are about the budget rather than the
    # cache. One session leaves room for checkpoints, and the pressure suites
    # need a budget about half the bytes their background requests publish.
    "laguna": {"sessions": 1, "cache_ram_bytes": 2_500_000_000},
}

# GGUF metadata value tags, for skipping a value this reader does not need.
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32 = 0, 1, 2, 3, 4, 5
_FLOAT32, _BOOL, _STRING, _ARRAY = 6, 7, 8, 9
_UINT64, _INT64, _FLOAT64 = 10, 11, 12
_SCALAR = {_UINT8: 1, _INT8: 1, _UINT16: 2, _INT16: 2, _UINT32: 4, _INT32: 4,
           _FLOAT32: 4, _BOOL: 1, _UINT64: 8, _INT64: 8, _FLOAT64: 8}


def _read_string(handle):
    (length,) = struct.unpack("<Q", handle.read(8))
    return handle.read(length).decode("utf-8", "replace")


def _skip_value(handle, tag):
    """Advance past one metadata value of any tag."""
    if tag in _SCALAR:
        handle.read(_SCALAR[tag])
        return
    if tag == _STRING:
        _read_string(handle)
        return
    if tag == _ARRAY:
        (element,) = struct.unpack("<I", handle.read(4))
        (count,) = struct.unpack("<Q", handle.read(8))
        if element in _SCALAR:
            handle.read(_SCALAR[element] * count)
        else:
            for _ in range(count):
                _skip_value(handle, element)
        return
    raise ValueError(f"unknown GGUF metadata tag {tag}")


def architecture(model_path):
    """The GGUF `general.architecture` of a model file, or None.

    `model_path` may be the first shard of a sharded set, which is where the
    metadata lives. A path that is not a GGUF, or that cannot be read, gives
    None and the harness keeps its own defaults.
    """
    if not model_path:
        return None
    try:
        with open(model_path, "rb") as handle:
            if handle.read(4) != b"GGUF":
                return None
            (version,) = struct.unpack("<I", handle.read(4))
            if version < 2:
                return None
            handle.read(8)
            (count,) = struct.unpack("<Q", handle.read(8))
            for _ in range(count):
                key = _read_string(handle)
                (tag,) = struct.unpack("<I", handle.read(4))
                if key == "general.architecture" and tag == _STRING:
                    return _read_string(handle)
                _skip_value(handle, tag)
    except (OSError, struct.error, ValueError):
        return None
    return None


def defaults_for(model_path):
    """The declared values for a model file, or an empty mapping."""
    return dict(DEFAULTS.get(architecture(model_path), {}))


def model_file(command, option):
    """The `--model` path in a server command, resolved, or None."""
    path = option(command, "--model")
    return Path(path) if path else None
