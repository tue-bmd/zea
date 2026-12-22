"""Cut a release from the changelog fragments and render its release notes.

Each pull request adds its entries as a fragment, `docs/source/changes/<PR>.<type>.rst`
with type `feature`, `changed` or `fixed`, instead of editing `changelog.rst`, so
pull requests never conflict over the changelog. The unreleased fragments are the
"Current" section: the docs render them there (see `docs/source/conf.py`), and a
release moves them into `changelog.rst`. See the comment at the top of the changelog
for the layout this relies on.

    # Write the fragments into `changelog.rst` under a new "v0.1.9 (YYYY-MM-DD)"
    # heading and delete them. Pre-releases (0.2.0rc1) change nothing: their
    # fragments stay until the final release.
    python .github/scripts/changelog.py release 0.1.9

    # Print the changes of a version as Markdown, for a PR or release body. A
    # version that has no section yet (a pre-release) prints the fragments. API
    # references link to the docs of `--docs-version` (default: v0.1.9).
    python .github/scripts/changelog.py notes 0.1.9 [--docs-version latest]

    # Check that pull request 727 adds a fragment. Fragments are deleted at each
    # release, so one named after the pull request can only come from it. Used by
    # the Changelog workflow.
    python .github/scripts/changelog.py check 727

    # Check that every entry, released or in a fragment, ends with its PR and
    # author, and that every fragment is well formed. Used by the Changelog
    # workflow, also on PRs that need no new entry.
    python .github/scripts/changelog.py lint
"""

import argparse
import datetime
import pathlib
import re
import sys
import urllib.request
import zlib

CHANGELOG = pathlib.Path(__file__).resolve().parents[2] / "docs" / "source" / "changelog.rst"
CHANGES = CHANGELOG.parent / "changes"
# Fragment type -> the subsection it goes in, in the order the subsections appear.
TYPES = {"feature": "New Features", "changed": "Changed", "fixed": "Fixed"}
FRAGMENT = re.compile(rf"(?P<pr>\d+)\.(?P<type>{'|'.join(TYPES)})\.rst")
# Files in CHANGES that are not fragments.
NOT_FRAGMENTS = ("README.md",)
CURRENT = "Current"

DOCS_URL = "https://zea.readthedocs.io/en/{version}/"
# As the `gh` role in docs/source/conf.py.
PR_URL = "https://github.com/tue-bmd/zea/pull/"
# `latest` builds from `main`, so it knows every object a release can mention.
INVENTORY_URL = DOCS_URL.format(version="latest") + "objects.inv"
# The inventory types each Sphinx role can resolve to; None accepts any Python object.
ROLE_TYPES = {
    "class": ("py:class",),
    "func": ("py:function", "py:method"),
    "meth": ("py:method",),
    "mod": ("py:module",),
    "attr": ("py:attribute", "py:property"),
    "exc": ("py:exception",),
    "data": ("py:data",),
    "const": ("py:data",),
    "obj": None,
    "ref": ("std:label",),
    "doc": ("std:doc",),
}

# A title line followed by an underline of at least the same length.
HEADING = re.compile(r"^(?P<title>\S.*)\n(?P<underline>([-^])\3+)$", re.MULTILINE)
VERSION = re.compile(r"\d+\.\d+\.\d+((a|b|rc)\d+)?")
PRE_RELEASE = re.compile(r"\d+\.\d+\.\d+(a|b|rc)\d+")
# An RST comment: ".." alone or followed by text, but not a directive (".. note::"),
# link target (".. _label:") or footnote (".. [1]").
# The end of an entry: "(:gh:`681` by :user:`handle`)", with more PRs or authors joined
# by "and" or ", ", e.g. "(:gh:`1` and :gh:`2` by :user:`a`, :gh:`3` by :user:`b`)".
_GROUP = r":gh:`\d+`(?:(?:, | and ):gh:`\d+`)* by :user:`[^`]+`(?:(?:, | and ):user:`[^`]+`)*"
ATTRIBUTION = re.compile(rf"\({_GROUP}(?:, {_GROUP})*\)$")
COMMENT = re.compile(r"\.\.(?:\s+(?!_|\[)(?!\S+::).*)?")
CODE_BLOCK = re.compile(r"\.\.\s+(?:code-block|code|sourcecode)::.*")


def heading(title, char):
    return f"{title}\n{char * len(title)}\n"


def split_sections(text):
    """Split the changelog into its preamble and a list of (title, body) sections."""
    matches = [m for m in HEADING.finditer(text) if m.group("underline")[0] == "-"]
    if not matches:
        sys.exit(f"no sections found in {CHANGELOG}")
    sections = []
    for match, next_match in zip(matches, matches[1:] + [None]):
        end = next_match.start() if next_match else len(text)
        sections.append((match.group("title"), text[match.end() : end].strip("\n")))
    return text[: matches[0].start()], sections


def join_sections(preamble, sections):
    parts = [preamble.rstrip("\n") + "\n\n\n"]
    for title, body in sections:
        parts.append(heading(title, "-") + ("\n" + body + "\n" if body else "") + "\n\n")
    return "".join(parts).rstrip("\n") + "\n"


def find_section(sections, title):
    for index, (section_title, body) in enumerate(sections):
        if section_title == title:
            return index, body
    return None, None


def find_version(sections, version):
    """The body of the section of `version`, whose title is "vX.Y.Z (date)"."""
    for section_title, body in sections:
        if section_title.split(" ")[0] == f"v{version}":
            return body
    return None


def drop_empty_subsections(body):
    """Remove subsections without any content, e.g. a "Fixed" with no entries."""
    matches = list(HEADING.finditer(body))
    if not matches:
        return body
    kept = [body[: matches[0].start()].strip("\n")]
    for match, next_match in zip(matches, matches[1:] + [None]):
        end = next_match.start() if next_match else len(body)
        content = body[match.end() : end].strip("\n")
        if content:
            kept.append(match.group(0) + "\n" + content)
    return "\n\n".join(part for part in kept if part)


def strip_blocks(body, start):
    """Remove each block whose first line matches `start`, e.g. a comment or code block."""
    kept, block_indent = [], None
    for line in body.splitlines():
        indent = len(line) - len(line.lstrip())
        # A block runs on over blank lines and lines indented deeper than its "..".
        if block_indent is not None and (not line.strip() or indent > block_indent):
            continue
        block_indent = indent if start.fullmatch(line.strip()) else None
        if block_indent is None:
            kept.append(line)
    return "\n".join(kept)


def strip_comments(body):
    """Remove RST comments, e.g. commented-out draft entries, which never render."""
    return strip_blocks(body, COMMENT)


def entries(body):
    """The bullets of a section, each on one line, ignoring comments and code examples."""
    body = strip_blocks(strip_comments(body), CODE_BLOCK)
    found, in_bullet = [], False
    for line in body.splitlines():
        if re.match(r"\s*- \S", line):
            found.append(line.strip())
            in_bullet = True
        elif in_bullet and line[:1].isspace() and line.strip():
            # An indented line right below a bullet continues it.
            found[-1] += " " + line.strip()
        else:
            in_bullet = False
    return found


def fragments():
    """The fragments as (path, PR number, type), and the names of other files in CHANGES.

    Sorted as they appear in the changelog: by subsection, then by PR number.
    """
    found, unknown = [], []
    if CHANGES.is_dir():
        for path in sorted(CHANGES.iterdir()):
            if path.name in NOT_FRAGMENTS:
                continue
            match = FRAGMENT.fullmatch(path.name)
            if match:
                found.append((path, int(match.group("pr")), match.group("type")))
            else:
                unknown.append(path.name)
    order = list(TYPES)
    found.sort(key=lambda fragment: (order.index(fragment[2]), fragment[1]))
    return found, unknown


def fragment_problems(path, pr):
    """What is wrong with the fragment at `path` of pull request `pr`, as messages."""
    name = f"{CHANGES.name}/{path.name}"
    text = strip_comments(path.read_text())
    problems = []
    if HEADING.search(text):
        problems.append(f"{name}: has a heading; the release adds the subsection headings")
    for line in text.splitlines():
        if line and not line[0].isspace() and not line.startswith("- "):
            problems.append(f"{name}: not a bullet or an indented continuation of one: {line}")
    found = entries(text)
    if not found:
        problems.append(f"{name}: has no entries; write each as a bullet, '- ...'")
    for entry in found:
        attribution = ATTRIBUTION.search(entry)
        if not attribution:
            problems.append(
                f"{name}: end the entry with (:gh:`{pr}` by :user:`<GitHub handle>`): {entry}"
            )
        elif f":gh:`{pr}`" not in attribution.group(0):
            problems.append(f"{name}: the entry does not cite its own pull request, :gh:`{pr}`")
    return problems


def all_fragment_problems():
    found, unknown = fragments()
    problems = [
        f"{CHANGES.name}/{name}: not a fragment; name it <PR number>.<{'|'.join(TYPES)}>.rst"
        for name in unknown
    ]
    for path, pr, _ in found:
        problems += fragment_problems(path, pr)
    return problems


def render_current():
    """The fragments as the body of a changelog section, with a subsection per type."""
    by_type = {}
    for path, _, kind in fragments()[0]:
        by_type.setdefault(kind, []).append(strip_comments(path.read_text()).strip("\n"))
    return "\n\n".join(
        heading(TYPES[kind], "^") + "\n".join(by_type[kind]) for kind in TYPES if kind in by_type
    )


def release(version, date):
    if PRE_RELEASE.fullmatch(version):
        print(f"{version} is a pre-release; leaving {CHANGELOG.name} and its fragments unchanged")
        return

    preamble, sections = split_sections(CHANGELOG.read_text())
    if find_version(sections, version) is not None:
        sys.exit(f"{CHANGELOG.name} already has a section for v{version}")
    index, _ = find_section(sections, CURRENT)
    if index is None:
        sys.exit(f"{CHANGELOG.name} has no {CURRENT!r} section")
    problems = all_fragment_problems()
    if problems:
        sys.exit("fix the changelog fragments first:\n" + "\n".join(f"  {p}" for p in problems))
    body = render_current()
    if not entries(body):
        sys.exit(f"no changelog fragments in {CHANGES} to release")

    # "Current" stays as it is: it renders whatever fragments the next PRs add.
    sections.insert(index + 1, (f"v{version} ({date})", body))
    CHANGELOG.write_text(join_sections(preamble, sections))
    found, _ = fragments()
    for path, _, _ in found:
        path.unlink()
    print(f"moved {len(found)} fragments under v{version} ({date}) in {CHANGELOG.name}")


def load_inventory(url=INVENTORY_URL):
    """Map each object in a Sphinx `objects.inv` to its (type, uri, display name)s."""
    # Read the Docs answers 403 to urllib's default User-Agent.
    request = urllib.request.Request(url, headers={"User-Agent": "zea-changelog"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read()
        # Four header lines, then zlib-compressed "name type priority uri display-name" lines.
        lines = zlib.decompress(data.split(b"\n", 4)[4]).decode().splitlines()
    except (OSError, IndexError, zlib.error, UnicodeDecodeError) as error:
        print(
            f"warning: could not read {url} ({error}); API references will not link",
            file=sys.stderr,
        )
        return {}
    inventory = {}
    for line in lines:
        match = re.fullmatch(
            r"(?P<name>.+?)\s+(?P<type>\S+:\S+)\s+-?\d+\s+(?P<uri>\S*)\s+(?P<display>.*)", line
        )
        if match is None:
            continue
        name = match.group("name")
        uri = match.group("uri")
        uri = uri[:-1] + name if uri.endswith("$") else uri
        display = name if match.group("display") == "-" else match.group("display")
        inventory.setdefault(name, []).append((match.group("type"), uri, display))
    return inventory


def resolve(inventory, role, target):
    """The (uri, display name) `role` resolves `target` to, or None."""
    allowed = ROLE_TYPES[role]
    for object_type, uri, display in inventory.get(target, []):
        if (object_type in allowed) if allowed else object_type.startswith("py:"):
            return uri, display
    return None


def convert_role(match, inventory, docs_url):
    """Render a cross-reference as a Markdown link to the docs, like Sphinx shows it."""
    role, content = match.group("role"), match.group("content")
    explicit = re.fullmatch(r"(?P<title>.+?)\s*<(?P<target>[^>]+)>", content)
    if explicit:
        title, target = explicit.group("title"), explicit.group("target")
    elif content.startswith("~"):
        target = content[1:]
        title = target.rsplit(".", 1)[-1]
    else:
        title = target = content

    found = resolve(inventory, role, target)
    if found is None:
        if inventory:
            print(
                f"warning: {match.group(0)} is not in the docs; it will not link", file=sys.stderr
            )
    elif not explicit and role in ("ref", "doc"):
        title = found[1]
    text = title if role in ("ref", "doc") else f"`{title}`"
    return f"[{text}]({docs_url}{found[0]})" if found else text


def rst_to_markdown(body, inventory, docs_url):
    """Convert the subset of RST used in the changelog to GitHub Markdown."""
    # Headings first, while their underlines still match.
    body = HEADING.sub(lambda m: f"### {m.group('title')}", drop_empty_subsections(body))
    # An explicit link, as GitHub expands a bare "#123" into the PR title in PR
    # descriptions (but not in releases); it links "@handle" by itself.
    body = re.sub(r":gh:`(\d+)`", rf"[#\1]({PR_URL}\1)", body)
    body = re.sub(r":user:`([^`]+)`", r"@\1", body)
    # Cross-references link to the API reference or doc page they point at.
    body = re.sub(
        rf":(?:py:)?(?P<role>{'|'.join(ROLE_TYPES)}):`(?P<content>[^`]+)`",
        lambda m: convert_role(m, inventory, docs_url),
        body,
    )
    body = re.sub(r"(?<!\])`([^`<]+?)\s*<([^>]+)>`__?", r"[\1](\2)", body)
    body = re.sub(r"``([^`]+)``", r"`\1`", body)
    return body.strip("\n") + "\n"


def notes(version, docs_version):
    _, sections = split_sections(CHANGELOG.read_text())
    body = find_version(sections, version)
    if body is None:
        if not PRE_RELEASE.fullmatch(version):
            sys.exit(f"{CHANGELOG.name} has no section for v{version}")
        body = render_current()
    body = strip_comments(body)
    if not entries(body):
        sys.exit(f"no changelog entries for v{version}")
    docs_url = DOCS_URL.format(version=docs_version or f"v{version}")
    sys.stdout.write(rst_to_markdown(body, load_inventory(), docs_url))


def check(pr):
    """Exit with an error unless pull request `pr` has a well-formed fragment.

    Releases delete the fragments, so a fragment named after the pull request can
    only have been added by it.
    """
    own = [path for path, number, _ in fragments()[0] if number == pr]
    if not own:
        sys.exit(f"no fragment {CHANGES.name}/{pr}.<{'|'.join(TYPES)}>.rst")
    problems = [problem for path in own for problem in fragment_problems(path, pr)]
    if problems:
        sys.exit("\n".join(problems))
    print(f"entries of #{pr}:")
    for path in own:
        for entry in entries(strip_comments(path.read_text())):
            print(f"  {path.name}: {entry}")


def lint():
    """Exit with an error unless every entry ends with its PR and author, and every
    fragment is well formed."""
    _, sections = split_sections(CHANGELOG.read_text())
    problems = [
        f"{CHANGELOG.name}: end the entry with (:gh:`<PR number>` by :user:`<GitHub handle>`): "
        + entry
        for _, body in sections
        for entry in entries(body)
        if not ATTRIBUTION.search(entry)
    ]
    _, current = find_section(sections, CURRENT)
    problems += [
        f"{CHANGELOG.name}: move this entry under {CURRENT!r} into a fragment: {entry}"
        for entry in entries(current or "")
    ]
    problems += all_fragment_problems()
    if problems:
        sys.exit("\n".join(problems))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    release_parser = commands.add_parser(
        "release", help="move the fragments into the changelog under a new version heading"
    )
    release_parser.add_argument("version", help="version without the leading v, e.g. 0.1.9")
    release_parser.add_argument(
        "--date", default=datetime.date.today().isoformat(), help="release date (default: today)"
    )
    notes_parser = commands.add_parser("notes", help="print the changes of a version as Markdown")
    notes_parser.add_argument("version", help="version without the leading v, e.g. 0.1.9")
    notes_parser.add_argument(
        "--docs-version",
        help="Read the Docs version API references link to (default: the released version, vX.Y.Z)",
    )
    check_parser = commands.add_parser("check", help="check that a pull request adds a fragment")
    check_parser.add_argument("pr", type=int, help="the pull request number, e.g. 727")
    commands.add_parser(
        "lint", help="check that every entry ends with its PR and author, and the fragments"
    )
    args = parser.parse_args()

    if args.command == "check":
        check(args.pr)
        return
    if args.command == "lint":
        lint()
        return
    version = args.version.strip().removeprefix("v")
    if not VERSION.fullmatch(version):
        sys.exit(
            f"invalid version {version!r}: expected X.Y.Z, optionally followed by aN, bN or rcN"
        )
    if args.command == "release":
        release(version, args.date)
    else:
        notes(version, args.docs_version)


if __name__ == "__main__":
    main()
