"""A small single-stroke block font for embossed labels.

Glyphs are polylines on a 4 × 6 grid (x right, y up, baseline at 0); lower
case has an x-height of 4 and descenders to -1.5.  Case is kept; accents are
drawn as marks over (or, for cedilla and ogonek, under) the base letter, and
unknown accents are dropped.  Unknown characters render as spaces.
Rendering buffers the strokes into Shapely polygons in millimetres.
"""
from __future__ import annotations

import unicodedata

from shapely.geometry import LineString, Point
from shapely.ops import unary_union

_O = [(1, 0), (0, 1), (0, 5), (1, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0)]
_P = [(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)]
_o = [(1, 0), (0, 1), (0, 3), (1, 4), (3, 4), (4, 3), (4, 1), (3, 0), (1, 0)]
_c = [(4, 3), (3, 4), (1, 4), (0, 3), (0, 1), (1, 0), (3, 0), (4, 1)]   # open on the right
_bowl = [(0, 3), (1, 4), (3, 4), (4, 3), (4, 1), (3, 0), (1, 0), (0, 1)]  # open on the left
_arch = [(0, 3), (1, 4), (3, 4), (4, 3), (4, 0)]

GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "A": [[(0, 0), (0, 4), (2, 6), (4, 4), (4, 0)], [(0, 3), (4, 3)]],
    "B": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)],
          [(3, 3), (4, 2), (4, 1), (3, 0), (0, 0)]],
    "C": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1)]],
    "D": [[(0, 0), (0, 6), (2.5, 6), (4, 4.5), (4, 1.5), (2.5, 0), (0, 0)]],
    "E": [[(4, 6), (0, 6), (0, 0), (4, 0)], [(0, 3), (3, 3)]],
    "F": [[(4, 6), (0, 6), (0, 0)], [(0, 3), (3, 3)]],
    "G": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 3), (2, 3)]],
    "H": [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]],
    "I": [[(1, 6), (3, 6)], [(2, 6), (2, 0)], [(1, 0), (3, 0)]],
    "J": [[(4, 6), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "K": [[(0, 0), (0, 6)], [(4, 6), (0, 2)], [(1.4, 3.4), (4, 0)]],
    "L": [[(0, 6), (0, 0), (4, 0)]],
    "M": [[(0, 0), (0, 6), (2, 3), (4, 6), (4, 0)]],
    "N": [[(0, 0), (0, 6), (4, 0), (4, 6)]],
    "O": [_O],
    "P": [_P],
    "Q": [_O, [(2.5, 1.5), (4, 0)]],
    "R": [_P, [(2, 3), (4, 0)]],
    "S": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 4), (1, 3), (3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "T": [[(0, 6), (4, 6)], [(2, 6), (2, 0)]],
    "U": [[(0, 6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 6)]],
    "V": [[(0, 6), (2, 0), (4, 6)]],
    "W": [[(0, 6), (1, 0), (2, 3), (3, 0), (4, 6)]],
    "X": [[(0, 6), (4, 0)], [(0, 0), (4, 6)]],
    "Y": [[(0, 6), (2, 3), (4, 6)], [(2, 3), (2, 0)]],
    "Z": [[(0, 6), (4, 6), (0, 0), (4, 0)]],
    "a": [[(4, 4), (4, 0)], _c],
    "b": [[(0, 6), (0, 0)], _bowl],
    "c": [_c],
    "d": [[(4, 6), (4, 0)], _c],
    "e": [[(0, 2), (4, 2), (4, 3), (3, 4), (1, 4), (0, 3), (0, 1), (1, 0), (3.5, 0)]],
    "f": [[(3.5, 6), (2.5, 6), (1.5, 5), (1.5, 0)], [(0, 4), (3, 4)]],
    "g": [[(4, 3), (3, 4), (1, 4), (0, 3), (0, 2), (1, 1), (3, 1), (4, 2)],
          [(4, 4), (4, -0.5), (3, -1.5), (1, -1.5), (0, -0.5)]],
    "h": [[(0, 6), (0, 0)], _arch],
    "i": [[(1, 4), (2, 4), (2, 0)], [(1, 0), (3, 0)], [(2, 5.5), (2, 5.5)]],
    "j": [[(2, 4), (3, 4), (3, -0.5), (2, -1.5), (0.5, -1.5)], [(3, 5.5), (3, 5.5)]],
    "k": [[(0, 6), (0, 0)], [(3.5, 4), (0, 1.5)], [(1.2, 2.36), (3.5, 0)]],
    "l": [[(1, 6), (2, 6), (2, 0.8), (2.8, 0), (3.5, 0)]],
    "m": [[(0, 0), (0, 4)], [(0, 3), (0.7, 4), (1.3, 4), (2, 3), (2, 0)],
          [(2, 3), (2.7, 4), (3.3, 4), (4, 3), (4, 0)]],
    "n": [[(0, 0), (0, 4)], _arch],
    "o": [_o],
    "p": [[(0, 4), (0, -1.5)], _bowl],
    "q": [[(4, 4), (4, -1.5)], _c],
    "r": [[(0, 0), (0, 4)], [(0, 2.5), (1.5, 4), (3, 4), (4, 3.2)]],
    "s": [[(4, 3.5), (3.5, 4), (0.5, 4), (0, 3.5), (0, 2.5), (0.5, 2), (3.5, 2), (4, 1.5),
           (4, 0.5), (3.5, 0), (0.5, 0), (0, 0.5)]],
    "t": [[(1.5, 5.5), (1.5, 1), (2.5, 0), (3.5, 0)], [(0, 4), (3.5, 4)]],
    "u": [[(0, 4), (0, 1), (1, 0), (3, 0), (4, 1)], [(4, 4), (4, 0)]],
    "v": [[(0, 4), (2, 0), (4, 4)]],
    "w": [[(0, 4), (1, 0), (2, 2.5), (3, 0), (4, 4)]],
    "x": [[(0, 4), (4, 0)], [(0, 0), (4, 4)]],
    "y": [[(0, 4), (2, 0)], [(4, 4), (1.25, -1.5)]],
    "z": [[(0, 4), (4, 4), (0, 0), (4, 0)]],
    "0": [_O, [(0.6, 1.2), (3.4, 4.8)]],
    "1": [[(1, 5), (2, 6), (2, 0)], [(1, 0), (3, 0)]],
    "2": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (0, 0), (4, 0)]],
    "3": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)],
          [(1.5, 3), (3, 3)]],
    "4": [[(3, 0), (3, 6), (0, 2), (4, 2)]],
    "5": [[(4, 6), (0, 6), (0, 3), (3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 1)]],
    "6": [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2), (3, 3), (0, 3)]],
    "7": [[(0, 6), (4, 6), (1, 0)]],
    "8": [[(1, 3), (0, 4), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (1, 3),
           (0, 2), (0, 1), (1, 0), (3, 0), (4, 1), (4, 2), (3, 3)]],
    "9": [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 4), (1, 3), (4, 3)]],
    ".": [[(2, 0), (2, 0)]],
    ",": [[(2, 0.4), (1.4, -1)]],
    ":": [[(2, 1), (2, 1)], [(2, 4), (2, 4)]],
    "-": [[(1, 3), (3, 3)]],
    "/": [[(0, 0), (4, 6)]],
    "'": [[(2, 6), (2, 4.6)]],
    "°": [[(1, 4.6), (1, 6), (2.6, 6), (2.6, 4.6), (1, 4.6)]],
    "(": [[(3, 6.5), (2, 5), (2, 1), (3, -0.5)]],
    ")": [[(1, 6.5), (2, 5), (2, 1), (1, -0.5)]],
    "&": [[(4, 0), (1, 4.5), (1, 5.5), (1.5, 6), (2.5, 6), (3, 5.5), (3, 4.5), (0, 2), (0, 1),
           (1, 0), (2.5, 0), (4, 2)]],
    ";": [[(2, 4), (2, 4)], [(2, 0.4), (1.4, -1)]],
    "!": [[(2, 6), (2, 1.8)], [(2, 0), (2, 0)]],
    "?": [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (2, 2.5), (2, 1.6)], [(2, 0), (2, 0)]],
    '"': [[(1.2, 6), (1.2, 4.6)], [(2.8, 6), (2.8, 4.6)]],
    "=": [[(0.5, 2), (3.5, 2)], [(0.5, 4), (3.5, 4)]],
    "+": [[(0.5, 3), (3.5, 3)], [(2, 1.5), (2, 4.5)]],
    "*": [[(2, 1.5), (2, 4.5)], [(0.7, 2.25), (3.3, 3.75)], [(0.7, 3.75), (3.3, 2.25)]],
    "<": [[(3.5, 5), (0.5, 3), (3.5, 1)]],
    ">": [[(0.5, 5), (3.5, 3), (0.5, 1)]],
    "[": [[(3, 6.5), (1.5, 6.5), (1.5, -0.5), (3, -0.5)]],
    "]": [[(1, 6.5), (2.5, 6.5), (2.5, -0.5), (1, -0.5)]],
}
# Under an accent i and j lose their dot.
_DOTLESS = {"i": [[(1, 4), (2, 4), (2, 0)], [(1, 0), (3, 0)]],
            "j": [[(2, 4), (3, 4), (3, -0.5), (2, -1.5), (0.5, -1.5)]]}

# Combining accents: strokes with y counted up from the top of the base
# letter (6 for capitals, 4 for lower case), or, for marks below, from the
# baseline.  Over capitals they are flattened so the line stays compact.
_ABOVE = {
    "\u0300": [[(1.3, 2), (2.7, 1)]],                                    # grave
    "\u0301": [[(1.3, 1), (2.7, 2)]],                                    # acute
    "\u0302": [[(1, 1), (2, 2), (3, 1)]],                                # circumflex
    "\u0303": [[(0.8, 1.2), (1.5, 1.8), (2.5, 1.2), (3.2, 1.8)]],        # tilde
    "\u0304": [[(1, 1.5), (3, 1.5)]],                                    # macron
    "\u0306": [[(1, 2), (1.5, 1.2), (2.5, 1.2), (3, 2)]],                # breve
    "\u0307": [[(2, 1.5), (2, 1.5)]],                                    # dot
    "\u0308": [[(1, 1.5), (1, 1.5)], [(3, 1.5), (3, 1.5)]],              # diaeresis
    "\u030a": [[(1.3, 0.9), (1.3, 2.3), (2.7, 2.3), (2.7, 0.9), (1.3, 0.9)]],  # ring
    "\u030b": [[(0.6, 1), (1.6, 2)], [(2.4, 1), (3.4, 2)]],              # double acute
    "\u030c": [[(1, 2), (2, 1), (3, 2)]],                                # caron
}
_BELOW = {
    "\u0327": [[(2, 0), (2, -0.6), (2.8, -1), (2, -1.6), (1.2, -1.6)]],  # cedilla
    "\u0328": [[(3, 0), (2.5, -0.8), (3, -1.5), (3.8, -1.5)]],           # ogonek
}
# Letters with no decomposition fall back to the nearest plain spelling.
_FALLBACK = str.maketrans({"ß": "ss", "·": "-", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L",
                           "đ": "d", "Đ": "D", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE",
                           "ı": "i", "‘": "'", "’": "'", "“": '"', "”": '"', "„": '"',
                           "«": '"', "»": '"', "–": "-", "—": "-"})
_ADVANCE = 6.0   # glyph width 4 plus spacing 2
_SPACE = 4.0


def normalise(text: str) -> str:
    """Decomposed ``text``: base letters followed by the accents we can draw."""
    decomposed = unicodedata.normalize("NFKD", text.translate(_FALLBACK))
    return "".join(c for c in decomposed
                   if not unicodedata.combining(c) or c in _ABOVE or c in _BELOW)


def _clusters(text: str) -> list[tuple[str, list[str]]]:
    """``(base, accents)`` pairs; a stray leading accent is dropped."""
    out: list[tuple[str, list[str]]] = []
    for c in normalise(text):
        if c in _ABOVE or c in _BELOW:
            if out:
                out[-1][1].append(c)
        else:
            out.append((c, []))
    return out


def text_width(text: str, height: float) -> float:
    """Advance width in mm of ``text`` at cap height ``height``."""
    unit = height / 6.0
    chars = [base for base, _marks in _clusters(text)]
    if not chars:
        return 0.0
    total = sum(_ADVANCE if c in GLYPHS else _SPACE for c in chars)
    return (total - 2.0) * unit


def _strokes(base: str, marks: list[str]) -> list[list[tuple[float, float]]]:
    above = [m for m in marks if m in _ABOVE]
    lines = list(_DOTLESS[base] if above and base in _DOTLESS else GLYPHS[base])
    top = 4.0 if base.islower() and base not in "bdfhklt" else 6.0
    # Stack several marks above one another (e.g. Vietnamese).
    lift, scale = (top + 0.6, 0.75) if top == 6.0 else (top, 1.0)
    for mark in above:
        lines += [[(mx, lift + my * scale) for mx, my in line] for line in _ABOVE[mark]]
        lift += 1.6 * scale
    for mark in marks:
        if mark in _BELOW:
            lines += _BELOW[mark]
    return lines


def render(text: str, height: float, stroke: float, *, x: float = 0.0, y: float = 0.0):
    """Polygons of ``text`` with its baseline-left corner at (x, y)."""
    unit = height / 6.0
    shapes = []
    cursor = x
    for char, marks in _clusters(text):
        if char not in GLYPHS:
            cursor += _SPACE * unit
            continue
        for line in _strokes(char, marks):
            points = [(cursor + gx * unit, y + gy * unit) for gx, gy in line]
            if len(set(points)) == 1:
                shapes.append(Point(points[0]).buffer(stroke * 0.6, quad_segs=4))
            else:
                shapes.append(LineString(points).buffer(stroke / 2, quad_segs=3, join_style="round"))
        cursor += _ADVANCE * unit
    return unary_union(shapes) if shapes else None
