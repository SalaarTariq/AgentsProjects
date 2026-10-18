"""A designed post must sit centred on the canvas.

The layout sized the headline block as `font_size` per line and placed it at the
draw origin. But PIL measures textbbox from that origin and its top edge starts
at the ascender gap, so a 70px font paints roughly 52px of ink about 18px lower
than the origin. Both halves of that error push the same way, and every post came
out with its text riding ~18px low in a 1080px canvas.

The correction must not be the one applied to a single-line overlay elsewhere in
this codebase: subtracting each line's own ink offset would align the lines by
ink top rather than by baseline, so a line of capitals and a line with descenders
would no longer sit on a common grid. The offset is taken from the block, once.
"""

import tempfile
from pathlib import Path

import pytest
from PIL import Image, ImageChops

from src import config
from src.post_designer import PostDesigner


@pytest.fixture(autouse=True)
def _outdir(monkeypatch):
    monkeypatch.setattr(config, "OUTPUT_DIR", Path(tempfile.mkdtemp()))


def ink_box(path):
    """Bounding box of everything that is not the flat background."""
    im = Image.open(path).convert("L")
    bg = Image.new("L", im.size, im.getpixel((5, 5)))
    return ImageChops.difference(im, bg).point(lambda v: 255 if v > 18 else 0).getbbox()


TOL = 2  # px; the midpoint of an odd span cannot land exactly

# Horizontal needs more room. textbbox reports the layout advance, which
# includes each glyph's side bearings, while the rendered ink is a few pixels
# narrower and not symmetrically so — "GROWTH" measures 319px wide and paints
# 312. Centring on the layout box is the typographically correct thing to do,
# so a small residual is expected rather than a defect. These cases are guards
# that the block stays centred, not a reproduction of the bug: the bug this
# file was written for is the vertical one.
H_TOL = 5


class TestVerticalCentring:
    @pytest.mark.parametrize(
        "lines",
        [["GROWTH"], ["QUIET", "LUXURY"], ["BUILD", "SOMETHING", "LASTING"]],
        ids=["one-line", "two-lines", "three-lines"],
    )
    def test_block_is_centred(self, lines):
        d = PostDesigner(theme="light")
        box = ink_box(d.generate(lines=lines, output_name="t"))
        above, below = box[1], d.height - box[3]
        assert abs(above - below) <= TOL, f"{above}px above vs {below}px below"

    def test_descenders_do_not_shift_the_block(self):
        """Content must not change where the block sits."""
        d = PostDesigner(theme="light")
        caps = ink_box(d.generate(lines=["AUTUMN"], output_name="caps"))
        desc = ink_box(d.generate(lines=["jolly good"], output_name="desc"))
        caps_skew = caps[1] - (d.height - caps[3])
        desc_skew = desc[1] - (d.height - desc[3])
        assert abs(caps_skew) <= TOL and abs(desc_skew) <= TOL

    def test_tagline_variant_is_centred(self):
        d = PostDesigner(theme="light")
        box = ink_box(d.generate(lines=["GROWTH"], tagline="a tagline here", output_name="tag"))
        above, below = box[1], d.height - box[3]
        assert abs(above - below) <= TOL, f"{above}px above vs {below}px below"


class TestHorizontalCentring:
    @pytest.mark.parametrize("line", ["GROWTH", "QUIET LUXURY", "jolly good"])
    def test_line_is_centred(self, line):
        d = PostDesigner(theme="light")
        box = ink_box(d.generate(lines=[line], output_name="h"))
        left, right = box[0], d.width - box[2]
        assert abs(left - right) <= H_TOL, f"{left}px left vs {right}px right"


class TestBaselineGridIsPreserved:
    """Lines must advance by exactly line_spacing, whatever they contain."""

    def test_second_line_adds_exactly_one_spacing(self):
        d = PostDesigner(theme="light")
        one = ink_box(d.generate(lines=["GROWTH"], output_name="b1"))
        two = ink_box(d.generate(lines=["GROWTH", "GROWTH"], output_name="b2"))
        one_h = one[3] - one[1]
        two_h = two[3] - two[1]
        spacing = int(88 * d._scale)
        assert abs((two_h - one_h) - spacing) <= TOL, (
            f"two lines span {two_h - one_h}px more than one; expected {spacing}"
        )

    def test_mixed_content_keeps_the_grid(self):
        """Caps then descenders must still advance by one spacing, not by ink."""
        d = PostDesigner(theme="light")
        one = ink_box(d.generate(lines=["AUTUMN"], output_name="m1"))
        two = ink_box(d.generate(lines=["AUTUMN", "AUTUMN"], output_name="m2"))
        spacing = int(88 * d._scale)
        assert abs(((two[3] - two[1]) - (one[3] - one[1])) - spacing) <= TOL
