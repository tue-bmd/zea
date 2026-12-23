"""Tests for the script that draws the figures of the geometry page in the docs."""

import re
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

DOCS = Path(__file__).parents[1] / "docs"


@pytest.fixture(scope="module")
def geometry_figures():
    """The figure script, which is not part of the zea package."""
    sys.path.insert(0, str(DOCS / "source"))
    try:
        import geometry_figures
    finally:
        sys.path.pop(0)
    return geometry_figures


@pytest.mark.parametrize("name", ["probe", "transmit", "grid", "frustum"])
def test_figure(geometry_figures, name, tmp_path):
    """Each figure still draws, and its SVG can be inlined next to the others."""
    svg = geometry_figures.write_svg(name, tmp_path).read_text(encoding="utf-8")

    ElementTree.fromstring(svg)  # well-formed
    ids = re.findall(r'\bid="([^"]*)"', svg)
    assert len(ids) == len(set(ids))
    assert all(name in id_ for id_ in ids)
    references = re.findall(r'href="#([^"]*)"|url\(#([^)]*)\)', svg)
    assert {a or b for a, b in references} <= set(ids)

    # Every colour is a CSS variable with the light value as fallback.
    without_variables = re.sub(r"var\([^)]*\)", "", svg)
    assert not re.findall(r"#[0-9a-f]{6}\b", without_variables)

    committed = DOCS / "_static" / "geometry" / f"{name}.svg"
    assert committed.exists(), f"Run docs/source/geometry_figures.py to create {committed}"


def test_colors_match_css(geometry_figures):
    """The preview colours are the ones the docs use."""
    css = (DOCS / "_static" / "custom.css").read_text(encoding="utf-8")
    for variable, light, dark in geometry_figures.COLORS.values():
        if variable.startswith("--geometry-"):
            assert set(re.findall(rf"{variable}: (#\w+);", css)) == {light, dark}
