"""HEXZ: decimal-heavy JSON stored exactly and compactly (2026-12-10).

Every maximal decimal digit run of MIN_DIGITS or more digits without a
leading zero is written in hexadecimal between the control bytes \\x01 and
\\x02 (hex_digits), and the result is one Zstandard frame at LEVEL. Decoding
restores the original bytes exactly (decimal_digits): JSON text never holds
raw control bytes, and input that does is refused rather than altered.

H-chain Q3 proofs are ~98% decimal digits of exact fractions whose
denominators are mostly powers of two, which hexadecimal exposes to the
compressor. On 40 H6 proofs: gzip 21.7 MB, Zstandard-19 of the same text
9.4 MB, HEXZ 5.4 MB.

The module has no project imports so that it can be bundled on its own. It
needs the zstd command, like the other Zstandard proof writers. Conversions
of large integers split them in halves: Python 3.11 converts between int and
decimal text in quadratic time and refuses more than 4300 digits by default.
"""

from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import tempfile

# Present in the source of every reader of HEXZ data (for capability checks).
SCHEMA = 'RPE_HEXZ_V1'
SUFFIX = '.hexz'
LEVEL = 19
MIN_DIGITS = 20

_DECIMAL_RUN = re.compile(rb'(?<![0-9])[1-9][0-9]{%d,}(?![0-9])' % (MIN_DIGITS-1))
_HEX_RUN = re.compile(rb'\x01([0-9a-f]+)\x02')
_SMALL_DIGITS = 3000  # below the default int/str digit limit of Python 3.11


@lru_cache(maxsize=256)
def _power_of_ten(digits):
    return 10**digits


def _decimal_int(text):
    """int(text) for unsigned decimal digits, by halves."""
    if len(text) <= _SMALL_DIGITS:
        return int(text)
    middle = len(text)//2
    return _decimal_int(text[:middle])*_power_of_ten(len(text)-middle) + _decimal_int(text[middle:])


def _decimal_text(value):
    """str(value) of a non-negative int: CPython 3.12's conversion through decimal.

    The same method as rpe_method_optimizer._outcome_text.
    """
    if value.bit_length() <= 9000:
        return str(value)
    import decimal

    powers = {}

    def power(width):
        result = powers.get(width)
        if result is None:
            if width <= 128:
                result = decimal.Decimal(2)**width
            elif width-1 in powers:
                result = powers[width-1]*2
            else:
                half = width >> 1
                result = power(half)*power(width-half)
            powers[width] = result
        return result

    def inner(number, width):
        if width <= 128:
            return decimal.Decimal(number)
        half = width >> 1
        high = number >> half
        return inner(number-(high << half), half) + inner(high, width-half)*power(half)

    with decimal.localcontext() as context:
        context.prec, context.Emax, context.Emin = decimal.MAX_PREC, decimal.MAX_EMAX, decimal.MIN_EMIN
        context.traps[decimal.Inexact] = True
        return str(inner(value, value.bit_length()))


def hex_digits(data):
    """`data` with its long decimal runs in hexadecimal, or None if it holds a delimiter byte."""
    if b'\x01' in data or b'\x02' in data:
        return None
    return _DECIMAL_RUN.sub(lambda match: b'\x01'+format(_decimal_int(match.group()), 'x').encode()+b'\x02', data)


def decimal_digits(data):
    """Invert hex_digits exactly."""
    return _HEX_RUN.sub(lambda match: _decimal_text(int(match.group(1), 16)).encode(), data)


def _zstd(arguments, data, timeout):
    return subprocess.run(['zstd', '-q', *arguments, '-c'], input=data, stdout=subprocess.PIPE,
                          check=True, timeout=timeout).stdout


def encode(data, *, timeout=600):
    """The HEXZ frame of `data` (bytes), verified to decode exactly; ValueError if `data` cannot be stored."""
    hexed = hex_digits(bytes(data))
    if hexed is None:
        raise ValueError('Data holds a HEXZ delimiter byte')
    frame = _zstd([f'-{LEVEL}', '--check'], hexed, timeout)
    if decode(frame, timeout=timeout) != data:
        raise ValueError('HEXZ frame does not reproduce its data')
    return frame


def decode(frame, *, timeout=600):
    """The original bytes of a HEXZ frame."""
    return decimal_digits(_zstd(['-d'], bytes(frame), timeout))


def write_file(path, data, *, mode=None):
    """Create `path` (never replacing it) holding the HEXZ frame of `data`, durably."""
    path = Path(path)
    frame = encode(data)
    with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, prefix='.hexz-', delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(frame)
            if mode is not None:
                os.fchmod(stream.fileno(), mode)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(pending, path)
        finally:
            pending.unlink(missing_ok=True)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)
    return len(frame)


def read_file(path):
    """The original bytes stored in a HEXZ file."""
    return decode(Path(path).read_bytes())
