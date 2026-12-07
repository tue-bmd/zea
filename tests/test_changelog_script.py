"""Tests for .github/scripts/changelog.py, which the release workflows use.

Those workflows only run at release time, so these guard the parts a release
depends on: writing the changelog fragments into a version, rendering release
notes, and the check that a pull request adds a fragment.
"""

import importlib.util
import sys
import zlib
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "changelog.py"
_spec = importlib.util.spec_from_file_location("changelog_script", _MODULE_PATH)
changelog = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = changelog
_spec.loader.exec_module(changelog)

PREAMBLE = """Changelog
=========

Intro text.

..
   - How-to comment with a bullet, which is not an entry.
"""

CHANGELOG = f"""{PREAMBLE}

Current
-------

.. changelog-current::


v0.1.8 (2026-10-01)
-------------------

Fixed
^^^^^
- An older fix (:gh:`637` by :user:`someone`)
"""

ENTRY = "- :class:`zea.ops.Normalize` clips its output (:gh:`681` by :user:`someone`)"

# A minimal inventory: Normalize is documented, anything else is not.
INVENTORY = {
    "zea.ops.Normalize": [("py:class", "_autosummary/zea.ops.html#zea.ops.Normalize", "-")]
}


@pytest.fixture
def changes(tmp_path, monkeypatch):
    """Point the script at a changelog and fragments in a temporary directory, offline.

    Returns the fragments directory, which has a README like the real one.
    """
    path = tmp_path / "changelog.rst"
    path.write_text(CHANGELOG)
    changes = tmp_path / "changes"
    changes.mkdir()
    (changes / "README.md").write_text("# Changelog fragments\n")
    monkeypatch.setattr(changelog, "CHANGELOG", path)
    monkeypatch.setattr(changelog, "CHANGES", changes)
    monkeypatch.setattr(changelog, "load_inventory", lambda: INVENTORY)
    return changes


def add(changes, name, text):
    (changes / name).write_text(text + "\n")


def test_release_writes_fragments_under_new_version(changes):
    add(changes, "681.fixed.rst", ENTRY)
    add(changes, "700.feature.rst", "- A feature (:gh:`700` by :user:`a`)")
    add(
        changes,
        "690.feature.rst",
        "- First (:gh:`690` by :user:`b`)\n- Second (:gh:`690` by :user:`b`)",
    )
    changelog.release("0.1.9", "2026-11-05")

    _, sections = changelog.split_sections(changelog.CHANGELOG.read_text())
    assert [title for title, _ in sections] == [
        "Current",
        "v0.1.9 (2026-11-05)",
        "v0.1.8 (2026-10-01)",
    ]
    # Current keeps rendering the fragments of the next release.
    assert sections[0][1] == ".. changelog-current::"
    # Subsections in their usual order, entries by PR number, absent ones left out.
    assert sections[1][1] == (
        "New Features\n^^^^^^^^^^^^\n"
        "- First (:gh:`690` by :user:`b`)\n- Second (:gh:`690` by :user:`b`)\n"
        "- A feature (:gh:`700` by :user:`a`)\n\n"
        f"Fixed\n^^^^^\n{ENTRY}"
    )
    # The fragments are gone; the README stays.
    assert [path.name for path in changes.iterdir()] == ["README.md"]


def test_release_leaves_rest_of_file_unchanged(changes):
    add(changes, "681.fixed.rst", ENTRY)
    changelog.release("0.1.9", "2026-11-05")
    after = changelog.CHANGELOG.read_text()

    assert after.startswith(PREAMBLE)
    assert after.endswith(CHANGELOG[CHANGELOG.index("v0.1.8") :])


def test_release_refuses_without_fragments(changes):
    with pytest.raises(SystemExit, match="no changelog fragments"):
        changelog.release("0.1.9", "2026-11-05")
    assert changelog.CHANGELOG.read_text() == CHANGELOG


def test_without_a_fragments_directory(changes):
    """A missing fragments directory means no fragments, not a crash."""
    (changes / "README.md").unlink()
    changes.rmdir()
    assert changelog.fragments() == ([], [])
    with pytest.raises(SystemExit, match="no changelog fragments"):
        changelog.release("0.1.9", "2026-11-05")


def test_release_refuses_invalid_fragments(changes):
    add(changes, "681.fixed.rst", ENTRY)
    add(changes, "682.fixed.rst", "- No attribution")
    with pytest.raises(SystemExit, match="682.fixed.rst"):
        changelog.release("0.1.9", "2026-11-05")
    assert changelog.CHANGELOG.read_text() == CHANGELOG
    assert (changes / "681.fixed.rst").exists()


def test_release_refuses_existing_version(changes):
    add(changes, "681.fixed.rst", ENTRY)
    with pytest.raises(SystemExit, match="already has a section"):
        changelog.release("0.1.8", "2026-11-05")


def test_pre_release_leaves_changelog_and_fragments_unchanged(changes):
    add(changes, "681.fixed.rst", ENTRY)
    changelog.release("0.2.0rc1", "2026-11-05")
    assert changelog.CHANGELOG.read_text() == CHANGELOG
    assert (changes / "681.fixed.rst").exists()


def test_render_current_strips_comments(changes):
    add(changes, "681.fixed.rst", f"..\n   A note to reviewers.\n\n{ENTRY}")
    assert changelog.render_current() == f"Fixed\n^^^^^\n{ENTRY}"


def test_rst_to_markdown():
    body = (
        "Fixed\n^^^^^\n"
        "- :class:`~zea.ops.Normalize` and :func:`zea.func.missing` use ``x`` and "
        "`a link <https://example.org>`_ (:gh:`681` by :user:`someone`)"
    )
    markdown = changelog.rst_to_markdown(body, INVENTORY, "https://zea.readthedocs.io/en/v0.1.9/")
    assert markdown == (
        "### Fixed\n"
        "- [`Normalize`](https://zea.readthedocs.io/en/v0.1.9/_autosummary/zea.ops.html"
        "#zea.ops.Normalize) and `zea.func.missing` use `x` and "
        "[a link](https://example.org) "
        "([#681](https://github.com/tue-bmd/zea/pull/681) by @someone)\n"
    )


def test_notes_of_released_and_pre_release_versions(changes, capsys):
    changelog.notes("0.1.8", None)
    assert capsys.readouterr().out == (
        "### Fixed\n- An older fix ([#637](https://github.com/tue-bmd/zea/pull/637) by @someone)\n"
    )

    # A pre-release has no section, so its notes come from the fragments.
    with pytest.raises(SystemExit, match="no changelog entries"):
        changelog.notes("0.2.0rc1", "latest")
    add(changes, "681.fixed.rst", ENTRY)
    changelog.notes("0.2.0rc1", "latest")
    out = capsys.readouterr().out
    assert out.startswith(
        "### Fixed\n- [`zea.ops.Normalize`](https://zea.readthedocs.io/en/latest/"
    )

    with pytest.raises(SystemExit, match="no section"):
        changelog.notes("0.1.9", None)


def test_check_requires_a_fragment_of_the_pr(changes):
    with pytest.raises(SystemExit, match="no fragment changes/681"):
        changelog.check(681)

    # Another PR's fragment does not count.
    add(changes, "700.fixed.rst", "- Another fix (:gh:`700` by :user:`b`)")
    with pytest.raises(SystemExit, match="no fragment"):
        changelog.check(681)

    add(changes, "681.fixed.rst", ENTRY)
    changelog.check(681)


@pytest.mark.parametrize(
    "attribution",
    [
        "(by :user:`someone`)",
        "(#681 by @someone)",
        "(:gh:`681`)",
        "(:gh:`681` by someone)",
        "",
    ],
)
def test_check_requires_pr_and_author(changes, attribution):
    add(changes, "681.fixed.rst", f"- A fix {attribution}".rstrip())
    with pytest.raises(SystemExit, match="end the entry with"):
        changelog.check(681)


@pytest.mark.parametrize(
    "attribution",
    [
        "(:gh:`681` by :user:`someone`)",
        "(:gh:`681` by :user:`a` and :user:`b`)",
        "(:gh:`1` and :gh:`681` by :user:`a`, :gh:`3` by :user:`b`)",
    ],
)
def test_check_accepts_pr_and_author(changes, attribution):
    add(changes, "681.fixed.rst", f"- A fix {attribution}")
    changelog.check(681)


def test_check_requires_the_fragment_to_cite_its_pr(changes):
    """Catches a fragment copied from another PR, or a typo in its name."""
    add(changes, "681.fixed.rst", "- A fix (:gh:`618` by :user:`someone`)")
    with pytest.raises(SystemExit, match="does not cite its own pull request"):
        changelog.check(681)


def test_check_requires_its_pr_in_the_attribution(changes):
    add(changes, "681.fixed.rst", "- Follow-up to :gh:`681` (:gh:`618` by :user:`someone`)")
    with pytest.raises(SystemExit, match="does not cite its own pull request"):
        changelog.check(681)


def test_check_accepts_a_wrapped_entry(changes):
    """RST lets a bullet wrap onto indented lines; the attribution may be on the last one."""
    add(
        changes,
        "681.fixed.rst",
        "- A long fix that wraps\n  onto the next line (:gh:`681` by :user:`a`)",
    )
    changelog.check(681)


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        pytest.param("", "has no entries", id="empty"),
        pytest.param("..\n   - A commented-out entry", "has no entries", id="only-comments"),
        pytest.param(f"Fixed\n^^^^^\n{ENTRY}", "has a heading", id="heading"),
        pytest.param(f"A paragraph.\n\n{ENTRY}", "not a bullet", id="paragraph"),
    ],
)
def test_check_rejects_malformed_fragments(changes, text, problem):
    add(changes, "681.fixed.rst", text)
    with pytest.raises(SystemExit, match=problem):
        changelog.check(681)


def test_entries_join_wrapped_lines():
    body = "- One that wraps\n  onto a second line\n- Another\n\nNot part of it"
    assert changelog.entries(body) == ["- One that wraps onto a second line", "- Another"]


def test_lint(changes):
    """Unlike `check`, `lint` covers every fragment and the released entries too."""
    changelog.lint()
    add(changes, "681.fixed.rst", ENTRY)
    changelog.lint()

    add(changes, "682.fix.rst", ENTRY)
    with pytest.raises(SystemExit, match=r"682.fix.rst: not a fragment"):
        changelog.lint()
    (changes / "682.fix.rst").unlink()

    add(changes, "683.changed.rst", "- No attribution")
    with pytest.raises(SystemExit, match="683.changed.rst: end the entry with"):
        changelog.lint()
    (changes / "683.changed.rst").unlink()

    changelog.CHANGELOG.write_text(
        CHANGELOG.replace(".. changelog-current::", f".. changelog-current::\n\n{ENTRY}")
    )
    with pytest.raises(SystemExit, match="into a fragment"):
        changelog.lint()

    changelog.CHANGELOG.write_text(CHANGELOG.replace("(:gh:`637`", "(:gh:637"))
    with pytest.raises(SystemExit, match="An older fix"):
        changelog.lint()


def test_the_real_changelog_and_fragments_pass_lint():
    """The real changelog and fragments follow the format the check enforces."""
    changelog.lint()


def test_load_inventory(tmp_path):
    """Reads a Sphinx objects.inv; urllib also opens file:// URLs, so no network is needed."""
    lines = [
        "zea.ops.Normalize py:class 1 _autosummary/zea.ops.html#$ -",
        "environment std:doc -1 environment.html Environment variables",
    ]
    header = b"# Sphinx inventory version 2\n# Project: zea\n# Version: \n# zlib below\n"
    inventory_path = tmp_path / "objects.inv"
    inventory_path.write_bytes(header + zlib.compress("\n".join(lines).encode()))

    inventory = changelog.load_inventory(inventory_path.as_uri())
    assert inventory["zea.ops.Normalize"] == [
        ("py:class", "_autosummary/zea.ops.html#zea.ops.Normalize", "zea.ops.Normalize")
    ]
    assert inventory["environment"] == [("std:doc", "environment.html", "Environment variables")]

    # An unreadable inventory gives notes without links instead of failing a release.
    inventory_path.write_bytes(b"not an inventory")
    assert changelog.load_inventory(inventory_path.as_uri()) == {}
    assert changelog.load_inventory((tmp_path / "missing.inv").as_uri()) == {}


def test_command_line(changes, monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["changelog.py", *args])
        changelog.main()

    add(changes, "681.fixed.rst", ENTRY)

    run("check", "681")
    run("lint")
    run("release", "v0.1.9", "--date", "2026-11-05")
    assert "v0.1.9 (2026-11-05)" in changelog.CHANGELOG.read_text()

    capsys.readouterr()
    run("notes", "0.1.9", "--docs-version", "latest")
    assert "/en/latest/" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="invalid version"):
        run("release", "0.1.9foo")
