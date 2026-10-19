"""A citation chip must stand for a passage the model was actually given.

linkifyCitations turned every [n] in the rendered answer into a link to
#src-<mid>-<n>. Two kinds of marker have no such anchor behind them:

  * numbers past the passage count. The model sometimes cites [9] when six
    passages reached it, and renderSourcesInto only ever creates ids 1..N, so
    the chip rendered as a live link to nothing. In a tool whose whole value is
    grounded citation, an authority that looks real and leads nowhere is the
    worst available failure.

  * brackets inside code. Drafting mode is asked for "a clean fenced code
    block", and a bracketed number in a draft clause — "the Indemnitee[1]" — is
    the document's own text, not a reference to the record.

Source-level assertions: this project has no JS runner. The behaviour was
checked by running the real function under node against marked-rendered
answers — see the commit message.
"""

import re
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parent.parent / "static" / "app.js"


@pytest.fixture(scope="module")
def src():
    return APP_JS.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def fn(src):
    """The body of linkifyCitations."""
    start = src.index("function linkifyCitations")
    return src[start : src.index("\n}", start)]


class TestSignature:
    def test_takes_a_source_count(self, fn):
        header = fn.splitlines()[0]
        assert "sourceCount" in header, f"no count parameter: {header}"

    @staticmethod
    def _call_sites(src):
        """Lines that call linkifyCitations, excluding its own declaration.

        A regex over the arguments is no good here — they nest
        (renderMarkdown(buffer)), so a non-greedy match to the first ")"
        truncates before the third argument.
        """
        return [
            line.strip()
            for line in src.splitlines()
            if "linkifyCitations(" in line and not line.lstrip().startswith("function ")
        ]

    def test_every_call_site_passes_one(self, src):
        calls = self._call_sites(src)
        assert calls, "no call sites found"
        for call in calls:
            assert call.count(",") >= 2, f"call without a source count: {call}"

    def test_count_comes_from_the_rendered_sources(self, src):
        """The rail renders pendingSources, so the ceiling must be its length."""
        for call in self._call_sites(src):
            assert "pendingSources.length" in call, call


class TestOutOfRangeMarkers:
    def test_range_is_checked(self, fn):
        assert "limit" in fn
        assert re.search(r">=\s*1", fn), "no lower bound on the marker"
        assert re.search(r"<=\s*limit", fn), "no upper bound on the marker"

    def test_unbacked_marker_is_left_as_text(self, fn):
        """Returning the original match keeps what the model wrote visible."""
        assert re.search(r"return\s+whole\s*;", fn), (
            "out-of-range markers must fall back to the literal text"
        )

    def test_missing_count_does_not_silently_drop_citations(self, fn):
        """An absent count must mean no ceiling, not a ceiling of zero."""
        assert "Infinity" in fn


class TestCodeRegionsAreSkipped:
    def test_a_code_pattern_exists(self, src):
        assert "CODE_SEGMENT_RE" in src

    @pytest.mark.parametrize("tag", ["pre", "code"])
    def test_pattern_covers_tag(self, src, tag):
        pattern = src[src.index("const CODE_SEGMENT_RE") :].split("\n")[0]
        assert tag in pattern, f"<{tag}> not excluded: {pattern}"

    def test_function_splits_on_code_regions(self, fn):
        assert ".split(" in fn and "CODE_SEGMENT_RE" in fn

    def test_code_segments_are_returned_untouched(self, fn):
        assert re.search(r"return\s+segment\s*;", fn), (
            "code segments must pass through without substitution"
        )
