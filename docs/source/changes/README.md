# Changelog fragments

Each pull request that users will notice adds its changelog entries here, as a file
named after the pull request and the kind of change:

- `<PR>.feature.rst`: New Features
- `<PR>.changed.rst`: Changed (also breaking changes and deprecations)
- `<PR>.fixed.rst`: Fixed

The file holds one bullet per entry, ending with the pull request and its author:

```rst
- :class:`zea.ops.Normalize` clips its output instead of its input, so results stay within ``output_range`` (:gh:`681` by :user:`tristan-deep`)
```

The docs show these files as "Current" in the changelog. The release writes them
into `docs/source/changelog.rst` and deletes them. See "Log your changes" in
[the contributing guide](https://zea.readthedocs.io/en/latest/contributing.html#changelog-entry).
