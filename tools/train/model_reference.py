"""Pure-Python reference reader and integer inference for S2FP format v2.

This intentionally uses only the standard library. It is independent of the
NumPy trainer and emits the same raw ``.golden`` records: 3072 feature bytes
followed by eight score bytes per row.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import struct
from pathlib import Path

FINGERPRINT_LEN = 3072
CATEGORY_COUNT = 8
MAX_LAYERS = 4
MAX_HIDDEN = 256
MAX_SHIFT = 62
MAX_VERSION_LEN = 64
MAX_REQUIREMENT_LEN = 255

_NUMBER = r"(?:0|[1-9][0-9]*)"
_IDENTIFIER = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_PRE = rf"{_IDENTIFIER}(?:\.{_IDENTIFIER})*"
_VERSION = re.compile(rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}(?:-{_PRE})?(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?\Z")
_CMP = rf"(?:(?:=|>=|>|<=|<|~|\^){_NUMBER}(?:\.{_NUMBER}(?:\.{_NUMBER}(?:-{_PRE})?)?)?|{_NUMBER}\.\*|{_NUMBER}\.{_NUMBER}\.\*)"
_REQUIREMENT = re.compile(rf"(?:\*|{_CMP}(?:, {_CMP}){{0,31}})\Z")


class ModelFormatError(ValueError):
    """Malformed or unsupported model bytes."""


@dataclass(frozen=True)
class Layer:
    shift: int
    biases: tuple[int, ...]
    multipliers: tuple[int, ...]
    weights: tuple[int, ...]  # row-major
    inputs: int
    outputs: int


@dataclass(frozen=True)
class Model:
    layout_version: str
    library_requirement: str
    dimensions: tuple[int, ...]
    layers: tuple[Layer, ...]


def _metadata(text: bytes, limit: int, pattern: re.Pattern[str], label: str) -> str:
    if not 1 <= len(text) <= limit:
        raise ModelFormatError(f"invalid {label} length")
    try:
        value = text.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ModelFormatError(f"invalid {label} encoding") from exc
    if not pattern.fullmatch(value):
        raise ModelFormatError(f"invalid or noncanonical {label}")
    return value


def _fnv1a(data: bytes) -> int:
    value = 0x811C9DC5
    for byte in data:
        value = ((value ^ byte) * 0x01000193) & 0xFFFFFFFF
    return value


def parse_model(data: bytes | bytearray | memoryview) -> Model:
    """Parse and validate a format v2 model, including checksum and safe bounds."""
    data = bytes(data)
    if len(data) < 8:
        raise ModelFormatError("truncated header")
    if data[:4] != b"S2FP":
        raise ModelFormatError("bad magic")
    version, count, reserved = struct.unpack_from("<HBB", data, 4)
    if version != 2:
        raise ModelFormatError("only format version 2 is supported")
    if reserved:
        raise ModelFormatError("nonzero header reserved field")
    if not 1 <= count <= MAX_LAYERS:
        raise ModelFormatError("layer count out of range")
    pos = 8
    def take(n: int) -> bytes:
        nonlocal pos
        if n < 0 or pos + n > len(data):
            raise ModelFormatError("truncated model")
        result = data[pos:pos+n]
        pos += n
        return result
    layout = _metadata(take(take(1)[0]), MAX_VERSION_LEN, _VERSION, "layout version")
    requirement = _metadata(take(take(1)[0]), MAX_REQUIREMENT_LEN, _REQUIREMENT, "library requirement")
    dimensions = struct.unpack("<" + "H" * (count + 1), take(2 * (count + 1)))
    if dimensions[0] != FINGERPRINT_LEN or dimensions[-1] != CATEGORY_COUNT or any(not 1 <= d <= MAX_HIDDEN for d in dimensions[1:-1]):
        raise ModelFormatError("dimensions out of range")
    expected_end = pos + sum(4 + out * (8 + inp) for inp, out in zip(dimensions, dimensions[1:]))
    if expected_end + 4 > len(data):
        raise ModelFormatError("truncated model")
    if expected_end + 4 < len(data):
        raise ModelFormatError("trailing bytes")
    if struct.unpack_from("<I", data, expected_end)[0] != _fnv1a(data[:expected_end]):
        raise ModelFormatError("checksum mismatch")
    layers = []
    for inputs, outputs in zip(dimensions, dimensions[1:]):
        shift = take(1)[0]
        if not 1 <= shift <= MAX_SHIFT or take(3) != b"\0\0\0":
            raise ModelFormatError("invalid shift or layer reserved field")
        biases = struct.unpack("<" + "i" * outputs, take(4 * outputs))
        multipliers = struct.unpack("<" + "i" * outputs, take(4 * outputs))
        weight_bytes = take(inputs * outputs)
        weights = tuple(b - 256 if b >= 128 else b for b in weight_bytes)
        if any(m < 0 for m in multipliers) or any(w == -128 for w in weights):
            raise ModelFormatError("invalid multiplier or weight")
        for row, bias in enumerate(biases):
            bound = abs(bias) + 255 * sum(abs(w) for w in weights[row * inputs:(row + 1) * inputs])
            if bound > 0x7FFFFFFF:
                raise ModelFormatError("32-bit accumulator may overflow")
        layers.append(Layer(shift, tuple(biases), tuple(multipliers), weights, inputs, outputs))
    if pos != expected_end:
        raise ModelFormatError("internal length mismatch")
    return Model(layout, requirement, tuple(dimensions), tuple(layers))


def _scores() -> tuple[int, ...]:
    # Python round uses ties-to-even, matching Rust's generated table values.
    return tuple(round(255 / (1 + math.exp(-(i - 128) / 16))) for i in range(256))

LOGISTIC = _scores()


def infer(model: Model, features: bytes | bytearray | memoryview) -> bytes:
    """Return the eight exact quantized scores for one 3072-byte fingerprint."""
    activation = tuple(bytes(features))
    if len(activation) != FINGERPRINT_LEN:
        raise ValueError(f"expected {FINGERPRINT_LEN} feature bytes")
    for index, layer in enumerate(model.layers):
        values = []
        for row, (bias, multiplier) in enumerate(zip(layer.biases, layer.multipliers)):
            start = row * layer.inputs
            acc = bias + sum(w * x for w, x in zip(layer.weights[start:start + layer.inputs], activation))
            scaled = (acc * multiplier + (1 << (layer.shift - 1))) >> layer.shift
            if index + 1 < len(model.layers):
                values.append(min(255, max(0, scaled)))
            else:
                values.append(min(127, max(-128, scaled)))
        activation = tuple(values)
    return bytes(LOGISTIC[value + 128] for value in activation)


def generate_golden(model: Model, features: bytes | bytearray | memoryview) -> bytes:
    """Create raw golden records from concatenated .x feature rows."""
    features = bytes(features)
    if len(features) % FINGERPRINT_LEN:
        raise ValueError("feature data length is not a whole number of rows")
    output = bytearray()
    for offset in range(0, len(features), FINGERPRINT_LEN):
        row = features[offset:offset + FINGERPRINT_LEN]
        output.extend(row)
        output.extend(infer(model, row))
    return bytes(output)


def generate_golden_file(model_path: Path, features_path: Path, output_path: Path) -> None:
    """Read a .s2fp and .x file and write the corresponding .golden file."""
    model = parse_model(model_path.read_bytes())
    output_path.write_bytes(generate_golden(model, features_path.read_bytes()))
