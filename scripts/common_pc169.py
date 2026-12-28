# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Shared exact utilities and runtime checks for PC-169."""

import json
import os
import sys

import mpmath as mp

# Strict refusal of Python optimization (-O / PYTHONOPTIMIZE), which strips asserts.
if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: python3 -O / PYTHONOPTIMIZE is refused for PC-169.\n")
    raise SystemExit(2)

# Configure high-precision mpmath / interval arithmetic.
mp.mp.dps = 80
mp.iv.dps = 80

try:
    import flint
    flint.ctx.dps = 80
    HAS_FLINT = True
except Exception:
    flint = None
    HAS_FLINT = False


def canonical_json_dumps(obj):
    """Deterministic UTF-8 JSON representation."""
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def write_json(path, obj):
    """Write deterministic canonical JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = canonical_json_dumps(obj)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def arb_str(val, digits=18):
    """Format an Arb ball or mpmath value deterministically."""
    if HAS_FLINT and isinstance(val, flint.arb):
        mid = float(val.mid())
        rad = float(val.rad())
        return {"mid": f"{mid:.{digits}g}", "rad": f"{rad:.6e}"}
    if isinstance(val, mp.iv.mpf):
        mid = mp.nstr(val.mid, digits)
        rad = mp.nstr(val.delta / 2, 6)
        return {"mid": mid, "rad": rad}
    return f"{float(val):.{digits}g}"


def make_ball(val, err="0"):
    """Construct an 80-dps certified ball (flint.arb if available, else mpmath.iv.mpf)."""
    if HAS_FLINT:
        v = flint.arb(str(val))
        e = flint.arb(str(err))
        if e != 0:
            # flint >= 0.6 removed .add_error; construct interval [v-e, v+e] directly.
            lo = v - e
            hi = v + e
            return flint.arb.union(lo, hi)
        return v
    v = mp.iv.mpf(str(val))
    e = mp.mpf(str(err))
    if e != 0:
        return mp.iv.mpf([v.a - e, v.b + e])
    return v


def ball_mid_rad(x):
    """Return (mid_float, rad_float) from an Arb or mpmath.iv ball."""
    if HAS_FLINT and isinstance(x, flint.arb):
        return float(x.mid()), float(x.rad())
    return float(x.mid), float(x.delta / 2)


def ball_contains_zero(x):
    """Return True iff 0 is strictly inside or on boundary of ball x."""
    if HAS_FLINT and isinstance(x, flint.arb):
        return bool(x.contains(0))
    return bool(x.a <= 0 <= x.b)


def ball_lo_hi(x):
    """Return conservative (lo_float, hi_float) bounds."""
    if HAS_FLINT and isinstance(x, flint.arb):
        lo = x.lower()
        hi = x.upper()
        return float(lo), float(hi)
    return float(x.a), float(x.b)


def ball_sqrt(x):
    return x.sqrt() if (HAS_FLINT and isinstance(x, flint.arb)) else mp.iv.sqrt(x)


def ball_cos(x):
    return x.cos() if (HAS_FLINT and isinstance(x, flint.arb)) else mp.iv.cos(x)


def ball_sin(x):
    return x.sin() if (HAS_FLINT and isinstance(x, flint.arb)) else mp.iv.sin(x)


def ball_pi():
    return flint.arb.pi() if HAS_FLINT else mp.iv.pi()
