"""Draw the figures of the geometry page (``docs/source/geometry.rst``).

Four figures share one coordinate frame, one colour per kind of variable and one view, so
they can be read side by side:

- ``probe``: the transducer frame and the probe parameters
- ``transmit``: origin, focus and steering angles of a transmit
- ``grid``: cartesian and polar pixel grids
- ``frustum``: the 3D frustum of scan conversion

Everything drawn comes from zea itself (:class:`zea.Parameters`, :class:`zea.Probe`,
:func:`zea.display.frustum_to_xyz`, ...), so a changed convention shows up in the figures.

Run it after changing a name or a convention, and commit the result::

    python docs/source/geometry_figures.py

This writes ``docs/_static/geometry/<name>.svg``. The page inlines these files, and their
colours are CSS variables (``--geometry-*`` in ``custom.css``), so one file serves both the
light and the dark theme. To look at the figures without building the docs, pass
``--preview <folder>``, which writes a light and a dark PNG of each instead.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from keras import ops

import zea
from zea.beamform import compute_element_normals
from zea.display import compute_scan_convert_3d_coordinates, frustum_to_xyz
from zea.probes import (
    create_curved_probe_geometry,
    create_probe_geometry,
    fit_curved_probe_radius,
)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "_static" / "geometry"
MM = 1e3  # all figures are drawn in mm

# Colour per role: CSS variable, light and dark value. The figures are drawn in the light
# values, which are then replaced by the variables, so every light value must be unique.
COLORS = {
    "ink": ("--color-foreground-primary", "#010101", "#cfd0d0"),
    "muted": ("--color-foreground-muted", "#6b6f76", "#81868d"),
    "paper": ("--color-background-primary", "#fefefe", "#131416"),
    "probe": ("--geometry-probe", "#b84a00", "#ff9d5c"),
    "transmit": ("--geometry-transmit", "#1261c4", "#74b3ff"),
    "grid": ("--geometry-grid", "#1f7a3d", "#6fd08c"),
    "angle": ("--geometry-angle", "#9b2fae", "#e29af0"),
}
THEMES = {
    "light": {role: light for role, (_, light, _) in COLORS.items()},
    "dark": {role: dark for role, (_, _, dark) in COLORS.items()},
}

RC = {
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "mathtext.fontset": "dejavusans",
    "lines.linewidth": 1.0,
    "lines.solid_capstyle": "round",
    "svg.fonttype": "path",
}
DASHED = (0, (4, 3))

# -- Drawing helpers ----------------------------------------------------------------------


def project(points, turn=32, tilt=24, distance=np.inf):
    """View of ``(..., 3)`` points: ``x`` to the right, ``y`` toward the viewer and ``z``
    down, seen from slightly above the array. Right-handed, like zea's frame.

    A finite ``distance`` from the viewer to the origin gives perspective.
    """
    x, y, z = np.moveaxis(np.asarray(points, dtype=float), -1, 0)
    turn, tilt = np.radians(turn), np.radians(tilt)
    right = x * np.cos(turn) - y * np.sin(turn)
    toward = x * np.sin(turn) + y * np.cos(turn)
    up = -z * np.cos(tilt) - toward * np.sin(tilt)
    nearness = toward * np.cos(tilt) - z * np.sin(tilt)
    return np.stack([right, up], axis=-1) / (1 - nearness / distance)[..., None]


def flat(points):
    """The x-z plane with ``z`` down, for ``(..., 3)`` points."""
    points = np.asarray(points, dtype=float)
    return np.stack([points[..., 0], -points[..., 2]], axis=-1)


class Panel:
    """An axes without frame that takes 3D points and draws them through ``view``."""

    def __init__(self, ax, view, theme, title=None):
        self.ax, self.view, self.theme = ax, view, theme
        ax.set_aspect("equal")
        ax.axis("off")
        if title:
            ax.set_title(title, color=theme["ink"], fontsize=9.5, fontweight="bold", pad=8)

    def line(self, *points, color="ink", **kwargs):
        points = np.concatenate([np.atleast_2d(p) for p in points])
        self.ax.plot(*self.view(points).T, color=self.theme[color], clip_on=False, **kwargs)

    def area(self, points, color="ink", alpha=0.12, **kwargs):
        # The zorder of lines, so that faces and lines cover each other in drawing order.
        style = dict(facecolor=self.theme[color], alpha=alpha, lw=0, clip_on=False, zorder=2)
        self.ax.fill(*self.view(points).T, **(style | kwargs))

    def surface(self, points, color="ink", shade=0.15, **kwargs):
        """Opaque face, tinted by ``shade``. It hides what was drawn before it."""
        self.area(points, "paper", alpha=1.0, **kwargs)
        self.area(points, color, alpha=shade, **kwargs)

    def dots(self, points, color="ink", size=3.0, **kwargs):
        self.ax.plot(
            *self.view(np.atleast_2d(points)).T,
            ls="",
            marker="o",
            ms=size,
            mew=0,
            clip_on=False,
            color=self.theme[color],
            **kwargs,
        )

    def arrow(self, start, end, color="ink", style="-|>", lw=1.2, **kwargs):
        start, end = self.view(np.asarray([start, end]))
        self.ax.annotate(
            "",
            xy=end,
            xytext=start,
            annotation_clip=False,
            arrowprops=dict(
                arrowstyle=style,
                color=self.theme[color],
                lw=lw,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=9,
                **kwargs,
            ),
        )

    def text(self, point, text, color="ink", offset=(0, 0), code=True, box=True, **kwargs):
        """Label at ``point``, moved by ``offset`` in typographic points."""
        kwargs = {"ha": "center", "va": "center", "fontsize": 8} | kwargs
        if code:
            kwargs["family"] = "DejaVu Sans Mono"
        backdrop = dict(facecolor=self.theme["paper"], edgecolor="none", alpha=0.85, pad=1.2)
        self.ax.annotate(
            text,
            xy=self.view(np.asarray(point)),
            xytext=offset,
            textcoords="offset points",
            annotation_clip=False,
            color=self.theme[color],
            bbox=backdrop if box else None,
            zorder=10,
            **kwargs,
        )

    def leader(self, point, text, color, offset):
        """Label moved by ``offset`` in typographic points, with a thin line to ``point``."""
        self.text(point, text, color, offset=offset, box=False)
        self.ax.annotate(
            "",
            xy=self.view(np.asarray(point)),
            xytext=np.asarray(offset) - [0, 5 * np.sign(offset[1])],
            textcoords="offset points",
            annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color=self.theme[color], lw=0.7, shrinkA=0, shrinkB=3),
        )

    def dimension(self, start, end, text, shift=(0, 0, 0), color="ink", at=0.5, **kwargs):
        """Dimension line from ``start`` to ``end``, moved by ``shift`` with extension lines."""
        start, end, shift = (np.asarray(p, dtype=float) for p in (start, end, shift))
        if shift.any():
            for point in (start, end):
                self.line(point, point + 1.08 * shift, color=color, lw=0.5, alpha=0.6)
        start, end = start + shift, end + shift
        self.arrow(start, end, color=color, style="<|-|>", lw=0.9)
        self.text(start + at * (end - start), text, color=color, **kwargs)

    def angle(self, points, text, color="angle", at=0.5, arrow=True, **kwargs):
        """Arc through ``points`` with an arrow head at its end."""
        self.line(points[:-1] if arrow else points, color=color, lw=1.3)
        if arrow:
            self.arrow(points[-3], points[-1], color=color, lw=1.3)
        self.text(points[int(at * (len(points) - 1))], text, color=color, **kwargs)

    def axes(self, length, origin=(0, 0, 0), names=("x", "y", "z")):
        origin = np.asarray(origin, dtype=float)
        length = np.broadcast_to(length, 3)
        nudge = {"x": (7, -2), "y": (-6, -5), "z": (0, -8)}
        for name in names:
            tip = origin + length["xyz".index(name)] * np.eye(3)["xyz".index(name)]
            self.arrow(origin, tip, color="ink", lw=1.4)
            self.text(tip, f"${name}$", offset=nudge[name], code=False, box=False, fontsize=11)


def direction(polar, azimuth=0.0):
    """Unit vector of a transmit steered to spherical angles ``polar`` and ``azimuth``."""
    return np.stack(
        np.broadcast_arrays(
            np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)
        ),
        axis=-1,
    )


def frustum(radius, lateral, elevation=0.0):
    """:func:`zea.display.frustum_to_xyz` with broadcasting, relative to the apex."""
    args = np.broadcast_arrays(
        *(np.asarray(a, dtype="float32") for a in (radius, lateral, elevation))
    )
    shape = args[0].shape
    xyz = frustum_to_xyz(*(ops.convert_to_tensor(a.reshape(-1)) for a in args))
    return np.stack([ops.convert_to_numpy(c) for c in xyz], axis=-1).reshape(*shape, 3)


def element_outline(center, width, height):
    """Corners of a flat element that faces ``+z``."""
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) / 2
    return center + np.pad(corners * [width, height], ((0, 0), (0, 1)))


# -- Figures ------------------------------------------------------------------------------


def draw_probe(theme):
    """Transducer frame with a flat array, and a curved array in the x-z plane."""
    probe = zea.Probe(
        probe_geometry=create_probe_geometry(n_el=8, pitch=1e-3),
        element_width=np.float32(0.7e-3),
        element_height=np.float32(4e-3),
        lens_thickness=np.float32(0.9e-3),
    )
    elements = probe.probe_geometry * MM
    width, height = float(probe.element_width) * MM, float(probe.element_height) * MM
    lens = np.array([0, 0, float(probe.lens_thickness) * MM])
    aperture = zea.Parameters(probe_geometry=probe.probe_geometry).aperture_size[0] * MM

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.6, 3.3), width_ratios=[1.5, 1], gridspec_kw={"wspace": 0.3}
    )
    panel = Panel(left, project, theme, "Transducer frame, flat array")

    # The lens is a slab in front of the elements; draw the faces the viewer can see.
    x_edge = elements[-1, 0] + width / 2
    front = np.array([[-x_edge, height / 2, 0], [x_edge, height / 2, 0]])
    side = np.array([[x_edge, height / 2, 0], [x_edge, -height / 2, 0]])
    for face in (front, side):
        slab = np.concatenate([face, face[::-1] + lens])
        panel.area(slab, "muted", alpha=0.25)
        panel.line(slab, slab[0], color="muted", lw=0.7)

    for center in elements:
        outline = element_outline(center, width, height)
        panel.area(outline, "paper", alpha=1.0)
        panel.area(outline, "probe", alpha=0.3)
        panel.line(outline, color="probe", lw=0.9)
    panel.axes((6.6, 4.6, 5.2))
    panel.dots(elements, "probe", size=4, zorder=6)

    back = np.array([0, -height / 2, 0])
    panel.dimension(
        elements[0],
        elements[0] + [aperture, 0, 0],
        "aperture_size[0]",
        shift=back + [0, -2.9, 0],
        color="probe",
        offset=(18, 9),
    )
    panel.dimension(
        elements[5], elements[6], "pitch", shift=back + [0, -0.9, 0], color="probe", offset=(8, 9)
    )
    near = np.array([0, height / 2, 0])
    panel.dimension(
        elements[0] - [width / 2, height / 2, 0],
        elements[0] - [width / 2, -height / 2, 0],
        "element_height",
        shift=(-0.7, 0, 0),
        color="probe",
        offset=(-36, 6),
    )
    below = np.array([0, 0.9, lens[2]])
    panel.dimension(
        elements[6] + near - [width / 2, 0, 0],
        elements[6] + near + [width / 2, 0, 0],
        "element_width",
        shift=below,
        color="probe",
        offset=(27, -14),
    )
    panel.dimension(
        elements[0] + near + [width / 2, 0, 0],
        elements[1] + near - [width / 2, 0, 0],
        "kerf",
        shift=below,
        color="probe",
        offset=(-6, -10),
    )
    corner = np.array([x_edge, -height / 2, 0])
    panel.dimension(
        corner, corner + lens, "lens_thickness", shift=(0.5, 0, 0), color="muted", offset=(40, 0)
    )
    panel.leader(elements[1], "probe_geometry[i]", "probe", offset=(-6, 52))
    for point, label, offset in [
        ((6.6, 0, 0), "lateral", (10, -14)),
        ((0, 4.6, 0), "elevation", (-22, -16)),
        ((0, 0, 5.2), "axial / depth", (38, -8)),
    ]:
        panel.text(point, label, "muted", offset=offset, code=False, box=False)

    left.set_xlim(-6.2, 7.2)
    left.set_ylim(-5.6, 4.0)

    # Curved array: the middle element is at the origin, the centre of curvature behind it.
    radius = 40e-3
    n_el = 17
    geometry = create_curved_probe_geometry(
        n_el, pitch=2 * radius * np.radians(38) / 16, radius=radius
    )
    normals = ops.convert_to_numpy(compute_element_normals(ops.convert_to_tensor(geometry)))
    center = np.array([0, 0, -fit_curved_probe_radius(geometry) * MM])
    geometry = geometry * MM

    panel = Panel(right, flat, theme, "Curved array")
    panel.line([-34, 0, 0], [34, 0, 0], color="muted", lw=0.8, ls=DASHED)
    panel.text([-34, 0, 0], "$z = 0$", "muted", offset=(2, -9), code=False, box=False)
    for i in (0, -1):
        panel.line(center, geometry[i], color="muted", lw=0.8, ls=DASHED)
    panel.line(geometry, color="probe", lw=1.0, alpha=0.5)
    panel.dots(geometry, "probe", size=4.5)
    for i in range(0, n_el, 2):
        if i != n_el // 2:
            panel.arrow(geometry[i], geometry[i] + 9 * normals[i], color="probe", lw=0.8)
    panel.text(
        geometry[-3] + 9 * normals[-3], "element normals", "probe", offset=(14, -11), code=False
    )
    panel.axes((38, 0, 16), names=("x", "z"))
    panel.dots(center, "probe", size=5)
    panel.text(center, "centre of curvature", "probe", offset=(0, 10), code=False, box=False)
    panel.arrow(center, [0, 0, 0], color="probe", style="<|-|>", lw=0.9)
    panel.text(0.68 * center, "radius of\ncurvature", "probe", code=False)
    panel.leader(geometry[-1], "probe_geometry", "probe", offset=(22, 22))
    right.set_xlim(-42, 42)
    right.set_ylim(-20, 48)
    return fig


def draw_transmit(theme):
    """Stored spherical angles, the same transmit in grid angles, and the wave types."""
    fig = plt.figure(figsize=(7.6, 6.2))
    spec = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.16)
    top = spec[0].subgridspec(1, 2, wspace=0.02).subplots()
    bottom = spec[1].subgridspec(1, 3, wspace=0.08).subplots()

    polar, azimuth, distance = np.radians(46), np.radians(38), 54.0
    focus = distance * direction(polar, azimuth)
    x, y, z = focus
    lateral, elevation = np.arctan2(x, z), np.arctan2(y, z)
    sweep = np.linspace(0, 1, 40)
    size_x, size_y = 42.0, 36.0
    foot = np.array([0, 0, z])

    # Two walls (the x-z and y-z planes) and a floor at the depth of the focal point. They
    # are all behind the beam, so the beam can be read against them.
    corner = np.zeros(3)
    walls = {
        "x-z plane": np.array([corner, (size_x, 0, 0), (size_x, 0, z), foot]),
        "y-z plane": np.array([corner, (0, size_y, 0), (0, size_y, z), foot]),
        "floor": np.array([foot, (size_x, 0, z), (size_x, size_y, z), (0, size_y, z)]),
    }

    def view(points):
        return project(points, turn=36, tilt=27, distance=230)

    titles = ("Transmit angles (spherical)", "Same beam, grid angles (projected)")
    for ax, title in zip(top, titles):
        spherical = ax is top[0]
        panel = Panel(ax, view, theme, title)
        for (name, wall), shade in zip(walls.items(), (0.05, 0.11, 0.17)):
            panel.surface(wall, "muted", shade=shade)
            panel.line(wall, wall[0], color="muted", lw=0.5, alpha=0.6)
        for i in range(1, 6):
            panel.line([7 * i, 0, z], [7 * i, size_y, z], color="muted", lw=0.4, alpha=0.4)
        for i in range(1, 5):
            panel.line([0, 7 * i, z], [size_x, 7 * i, z], color="muted", lw=0.4, alpha=0.4)

        if spherical:
            # The vertical plane through the z axis and the beam holds theta; phi turns it.
            panel.surface(np.array([corner, foot, focus]), "angle", shade=0.16)
            panel.line(foot, focus, color="angle", lw=1.0)
        else:
            for shadow in ((x, 0, z), (0, y, z)):
                panel.area(np.array([corner, foot, shadow]), "angle", alpha=0.16)
                panel.line(corner, shadow, color="angle", lw=1.3)
                panel.line(focus, shadow, color="muted", lw=0.9, ls=DASHED)

        strip = element_outline(corner, 2 * size_x - 28, 5)
        panel.surface(strip, "probe", shade=0.35)
        panel.line(strip, color="probe", lw=0.8)
        panel.axes((size_x + 7, size_y + 7, z + 10))
        panel.arrow(corner, focus, color="transmit", lw=2.0)
        panel.dots(focus, "transmit", size=7)
        panel.dots(corner, "transmit", size=6, zorder=6)

        if spherical:
            panel.leader(corner, "transmit_origins", "transmit", offset=(-24, 30))
            panel.text(focus, "focal point", "transmit", offset=(0, -12), code=False)
            slope = view(focus)
            panel.text(
                0.41 * focus,
                "focus_distances",
                "transmit",
                fontsize=7.5,
                offset=(9, 4),
                rotation=np.degrees(np.arctan2(slope[1], slope[0])),
                box=False,
            )
            panel.angle(
                22 * direction(polar * sweep, azimuth),
                "polar_angles θ",
                at=0.0,
                offset=(-42, -20),
            )
            # Wide enough to start clear of the beam, on the +x direction it is measured from.
            arc = foot + 18 * direction(np.pi / 2, azimuth * sweep)
            panel.line(foot, arc[0], color="angle", lw=1.0)
            panel.angle(arc, "azimuth_angles φ", at=0.0, offset=(44, 3))
        else:
            panel.angle(
                25 * direction(lateral * sweep),
                "lateral angle\natan(x/z)",
                at=1.0,
                offset=(36, 8),
                code=False,
                box=False,
            )
            panel.angle(
                25 * direction(elevation * sweep, np.pi / 2),
                "elevation angle\natan(y/z)",
                at=1.0,
                offset=(-42, -20),
                code=False,
            )
        ax.set_xlim(-34, 46)
        ax.set_ylim(-66, 16)

    # The sign of focus_distances sets the wave type.
    probe = create_probe_geometry(n_el=17, pitch=1.5e-3) * MM
    theta = np.radians(18)
    beam = direction(theta)
    waves = [
        ("Focused", "focus_distances > 0", 24.0),
        ("Diverging", "focus_distances < 0", -14.0),
        ("Plane wave", "focus_distances = inf (or 0)", np.inf),
    ]
    for ax, (title, label, distance) in zip(bottom, waves):
        panel = Panel(ax, flat, theme, title)
        ax.text(
            0.5, 1.0, label, transform=ax.transAxes, ha="center", va="top", fontsize=8,
            family="DejaVu Sans Mono", color=theme["transmit"],
        )  # fmt: skip
        ends = probe[[0, -1]]
        if np.isinf(distance):
            rays = [(end, end + 30 * beam) for end in ends]
            fronts = [ends.mean(0) + d * beam + np.outer([-11.5, 11.5], [beam[2], 0, -beam[0]])
                      for d in (8, 15, 22)]  # fmt: skip
        else:
            source = distance * beam
            away = (ends - source) / np.linalg.norm(ends - source, axis=1, keepdims=True)
            if distance > 0:
                rays = [(end, source - 9 * ray) for end, ray in zip(ends, away)]
                radii = (8, 13, 18)
            else:
                rays = [(end, end + 17 * ray) for end, ray in zip(ends, away)]
                radii = (21, 26, 31)
                for end in ends:
                    panel.line(source, end, color="transmit", lw=0.8, ls=DASHED, alpha=0.8)
            limits = np.arctan2(away[:, 0], away[:, 2])
            if distance > 0:  # the angles point back at the array, so avoid the +-pi jump
                limits = np.unwrap(limits)
            fronts = [source + r * direction(np.linspace(*limits, 40)) for r in radii]
            panel.dots(source, "transmit", size=6)
            text = "focal point" if distance > 0 else "virtual source"
            offset = (32, 0) if distance > 0 else (0, 9)
            panel.text(source, text, "transmit", offset=offset, code=False, box=False)
        for ray in rays:
            panel.line(*ray, color="transmit", lw=1.0)
        for front in fronts:
            panel.line(front, color="transmit", lw=0.8, alpha=0.55)
        panel.line([-19, 0, 0], [19, 0, 0], color="muted", lw=0.6, ls=DASHED)
        panel.dots(probe, "probe", size=3.5)
        panel.line([0, 0, 0], [0, 0, 27], color="muted", lw=0.8, ls=DASHED)
        length = distance if distance > 0 and np.isfinite(distance) else 26
        panel.arrow([0, 0, 0], length * beam, color="transmit", lw=1.6)
        arc = 19 if distance > 0 else 20
        panel.angle(arc * direction(theta * sweep), "θ", offset=(0, -8), code=False)
        panel.dots([0, 0, 0], "transmit", size=5, zorder=6)
        ax.set_xlim(-21, 25)
        ax.set_ylim(-34, 24)
    return fig


def _grid_parameters(grid_type):
    radius, n_el = 40e-3, 32
    return zea.Parameters(
        probe_geometry=create_curved_probe_geometry(
            n_el=n_el, pitch=2 * radius * np.radians(30) / (n_el - 1), radius=radius
        ),
        grid_type=grid_type,
        lateral_angle_limits=(-np.radians(32), np.radians(32)),
        xlims=(-45e-3, 45e-3),
        zlims=(10e-3, 80e-3),
        grid_size_x=13,
        grid_size_z=11,
        n_el=n_el,
        n_tx=1,
    )


def draw_grid(theme):
    """Cartesian and polar pixel grid in front of the same curved array."""
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.4), sharey=True, gridspec_kw={"wspace": 0.03})

    for ax, grid_type in zip(axes, ("cartesian", "polar")):
        parameters = _grid_parameters(grid_type)
        grid = parameters.grid * MM
        zlims = np.asarray(parameters.zlims) * MM
        x0, x1, _, _, z0, z1 = parameters.extent * MM
        probe = parameters.probe_geometry * MM

        panel = Panel(ax, flat, theme, f"grid_type='{grid_type}'")
        ax.title.set_family("DejaVu Sans Mono")
        panel.line([-74, 0, 0], [74, 0, 0], color="muted", lw=0.8, ls=DASHED)
        panel.text([-74, 0, 0], "$z = 0$", "muted", offset=(10, 7), code=False, box=False)
        for row in grid:
            panel.line(row, color="grid", lw=0.4, alpha=0.6)
        for column in grid.transpose(1, 0, 2):
            panel.line(column, color="grid", lw=0.4, alpha=0.6)
        outline = np.concatenate([grid[0], grid[:, -1], grid[-1, ::-1], grid[::-1, 0]])
        panel.area(outline, "grid", alpha=0.1)
        panel.line(outline, color="grid", lw=1.6)
        panel.dots(grid.reshape(-1, 3), "grid", size=2.2)
        panel.dots(probe, "probe", size=3)

        # Depths along the central ray mean the same for both grids.
        for z, x, name in [(zlims[0], 5.5, "zlims[0]"), (zlims[1], -5.5, "zlims[1]")]:
            panel.arrow([x, 0, 0], [x, 0, z], color="grid", style="<|-|>", lw=1.0)
            panel.line([0, 0, z], [1.3 * x, 0, z], color="grid", lw=0.7)
        panel.text([-5.5, 0, 0.38 * zlims[1]], "zlims[1]", "grid")

        if grid_type == "cartesian":
            panel.text([5.5, 0, zlims[0] / 2], "zlims[0]", "grid", offset=(25, 0))
            panel.text(probe[-1], "probe_geometry", "probe", offset=(12, 11), box=False)
            z = zlims[1] + 9
            for x, name, offset in [(x0, "xlims[0]", -1), (x1, "xlims[1]", 1)]:
                panel.line([x, 0, z1], [x, 0, z + 2], color="grid", lw=0.5, alpha=0.6)
                panel.arrow([0, 0, z], [x, 0, z], color="grid", lw=1.0)
                panel.text([x / 2, 0, z], name, "grid")
            panel.line([0, 0, z - 2], [0, 0, z + 2], color="grid", lw=0.7)
            panel.text([0, 0, z], "$x = 0$", "muted", offset=(0, -11), code=False, box=False)
            panel.text([x1, 0, z0], "extent", "grid", offset=(20, -4), box=False)
            continue

        apex = np.array([0, 0, -float(parameters.distance_to_apex) * MM])
        rlims = np.asarray(parameters.rlims) * MM
        limits = np.asarray(parameters.lateral_angle_limits)
        for limit in limits:
            panel.line(apex, apex + rlims[0] * direction(limit), color="muted", lw=0.8, ls=DASHED)
        panel.line(apex, [0, 0, 0], color="muted", lw=0.8, ls=DASHED)
        box = np.array([[x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1], [x0, 0, z0]])
        panel.line(box, color="grid", lw=1.0, ls=DASHED)
        panel.text([x1, 0, z1], "extent", "grid", offset=(20, 2))
        # The sector fills the space next to this arrow, so its label is beside the sector.
        label = np.array([32, 0, 7.5])
        panel.line([5.5, 0, zlims[0] / 2], label, color="grid", lw=0.7)
        panel.text(label, "zlims[0]", "grid", offset=(1, 0), ha="left", box=False)

        # Radii are measured along a ray, so draw them next to the first column.
        ray, outward = direction(limits[0]), direction(limits[0] - np.pi / 2)
        tilt = np.degrees(np.pi / 2 + limits[0])
        for r, shift, name, at in [
            (rlims[0], 6, "rlims[0]", 0.5),
            (rlims[1], 14, "rlims[1]", 0.62),
        ]:
            panel.dimension(
                apex,
                apex + r * ray,
                name,
                shift=shift * outward,
                color="grid",
                at=at,
                rotation=tilt,
            )
        panel.dimension(
            apex, [0, 0, 0], "distance_to_apex", shift=(30, 0, 0), color="grid", offset=(42, 0)
        )
        radius = rlims[1] + 9
        for i, limit in enumerate(limits):
            panel.line(
                apex + rlims[1] * direction(limit),
                apex + (radius + 2) * direction(limit),
                color="angle",
                lw=0.5,
                alpha=0.6,
            )
            panel.angle(
                apex + radius * direction(np.linspace(0, limit, 30)),
                f"lateral_angle_limits[{i}]",
                offset=(-14 if i == 0 else 14, -13),
                fontsize=7.5,
            )
        panel.line([0, 0, radius + apex[2] - 2], [0, 0, radius + apex[2] + 2], lw=0.7)
        panel.dots(apex, "ink", size=5)
        panel.text(apex, "apex", offset=(0, 9), code=False, box=False)

    axes[0].set_xlim(-80, 80)
    axes[1].set_xlim(-80, 80)
    axes[0].set_ylim(-98, 50)
    return fig


def draw_frustum(theme):
    """The 3D frustum of scan conversion with its limits and bounding box."""
    lateral = np.radians([-36, 36])
    elevation = np.radians([-24, 24])
    rlims, distance_to_apex = np.array([34.0, 100.0]), 14.0
    _, converted = compute_scan_convert_3d_coordinates(
        (16, 16, 16),
        rlims=tuple(rlims),
        lateral_angle_limits=tuple(lateral),
        elevation_angle_limits=tuple(elevation),
        distance_to_apex=distance_to_apex,
        resolution=5.0,
    )
    extent = ops.convert_to_numpy(converted["extent"])
    apex = np.array([0, 0, -distance_to_apex])

    def at(radius, lateral, elevation=0.0):
        return apex + frustum(radius, lateral, elevation)

    def view(points):
        return project(points, turn=36, tilt=27, distance=420)

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 4.6), gridspec_kw={"wspace": 0.26})
    lat, ele, rad = (np.linspace(*limits, 40) for limits in (lateral, elevation, rlims))

    # Left: the volume as a solid, with only the three faces the viewer can see.
    panel = Panel(left, view, theme, "Volume")
    box = extent.reshape(3, 2)
    near = np.array([box[0, 1], box[1, 1], box[2, 0]])  # corner closest to the viewer

    def box_edges(at_front):
        for axis in range(3):
            others = [i for i in range(3) if i != axis]
            for i in range(2):
                for j in range(2):
                    ends = np.empty((2, 3))
                    ends[:, axis] = box[axis]
                    ends[:, others[0]], ends[:, others[1]] = box[others[0], i], box[others[1], j]
                    if at_front == (ends == near).all(axis=1).any():
                        yield ends

    for edge in box_edges(at_front=False):
        panel.line(edge, color="grid", lw=0.7, ls=DASHED, alpha=0.7)
    for a in lateral:
        for e in elevation:
            panel.line(apex, at(rlims[0], a, e), color="muted", lw=0.7, ls=DASHED)

    def patch(u, v, face, shade):
        """Curved face over the parameters ``u`` and ``v``, with its sample lines."""
        rim = np.concatenate(
            [face(u, v[0]), face(u[-1], v), face(u[::-1], v[-1]), face(u[0], v[::-1])]
        )
        panel.surface(rim, "grid", shade=shade)
        for fraction in (0.2, 0.4, 0.6, 0.8):
            panel.line(face(u[0] + fraction * np.ptp(u), v), color="grid", lw=0.5, alpha=0.7)
            panel.line(face(u, v[0] + fraction * np.ptp(v)), color="grid", lw=0.5, alpha=0.7)
        panel.line(rim, rim[:1], color="grid", lw=1.5)

    patch(lat, ele, lambda a, e: at(rlims[0], a, e), 0.08)
    patch(rad, ele, lambda r, e: at(r, lateral[1], e), 0.38)
    patch(rad, lat, lambda r, a: at(r, a, elevation[1]), 0.22)
    for edge in box_edges(at_front=True):
        panel.line(edge, color="grid", lw=0.7, ls=DASHED, alpha=0.7)
    panel.text([box[0, 1], box[1, 1], box[2, 1]], "extent", "grid", offset=(0, -10))
    for r, shift, name, where in [(rlims[0], 9, "rlims[0]", 0.5), (rlims[1], 24, "rlims[1]", 0.6)]:
        edge = at(r, lateral[1], elevation[0])
        panel.dimension(apex, edge, name, shift=(shift, -shift, 0), color="grid", at=where)

    # Right: the two planes through the apex in which the angles are measured.
    panel = Panel(right, view, theme, "Angles")

    def section(limits, to_angles, shade):
        rim = at(rlims[1], *to_angles(np.linspace(*limits, 40)))
        panel.surface(np.concatenate([[apex], rim]), "angle", shade=shade)
        inner = at(rlims[0], *to_angles(np.linspace(*limits, 40)))
        panel.area(np.concatenate([inner, rim[::-1]]), "grid", alpha=0.16)
        panel.line(inner[0], rim, inner[::-1], color="grid", lw=1.2)
        for limit in limits:
            if limit:
                panel.line(apex, at(rlims[1], *to_angles(limit)), color="angle", lw=1.0)

    # From back to front: the far half of the y-z plane, the x-z plane, the near half.
    section((elevation[0], 0), lambda e: (0 * e, e), 0.2)
    section(lateral, lambda a: (a, 0 * a), 0.08)
    section((0, elevation[1]), lambda e: (0 * e, e), 0.2)

    # Hidden outline of the far half, which the x-z plane covers.
    hidden = at(rlims[1], 0.0, np.linspace(elevation[0], 0, 40))
    panel.line(apex, hidden, color="angle", lw=0.7, ls=DASHED, alpha=0.7)

    sweep = np.linspace(0, 1, 40)
    radius = rlims[0] + 0.5 * np.ptp(rlims)
    for i, offset in enumerate([(-59, 13), (62, -9)]):
        arc = at(radius, lateral[i] * sweep)
        panel.angle(
            arc, f"lateral_angle_limits[{i}]", at=1.0, offset=offset, fontsize=7.5, box=False
        )
    for i, offset in enumerate([(62, 48), (-48, -44)]):
        arc = at(radius, 0.0, elevation[i] * sweep)
        # The far half is behind the x-z plane, so its arc is dashed.
        if i == 0:
            panel.line(arc, color="angle", lw=1.0, ls=DASHED)
            panel.leader(arc[-1], f"elevation_angle_limits[{i}]", "angle", offset)
        else:
            panel.angle(arc, f"elevation_angle_limits[{i}]", at=1.0, offset=offset, fontsize=7.5)

    for ax in (left, right):
        panel = Panel(ax, view, theme)
        panel.dots(apex, "ink", size=5)
        panel.text(apex, "apex", offset=(0, 9), code=False, box=False)
        ax.set_xlim(-84, 92)
        ax.set_ylim(-122, 24)
    panel.axes((78, 62, rlims[1] - distance_to_apex + 16))
    panel.dimension(
        apex, [0, 0, 0], "distance_to_apex", shift=(-22, 0, 0), color="grid", offset=(-42, 0)
    )
    return fig


FIGURES = {
    "probe": draw_probe,
    "transmit": draw_transmit,
    "grid": draw_grid,
    "frustum": draw_frustum,
}


# -- Output -------------------------------------------------------------------------------


def themed_svg(svg: str, name: str) -> str:
    """Make a matplotlib SVG ready to inline: CSS variables for colours, no fixed size."""
    svg = svg[svg.index("<svg") :]
    svg = re.sub(r"\s*<metadata>.*?</metadata>", "", svg, flags=re.DOTALL)
    # Several figures share a page, so ids must differ between them.
    svg = re.sub(r'\bid="', f'id="{name}-', svg)
    svg = re.sub(r'href="#', f'href="#{name}-', svg)
    svg = svg.replace("url(#", f"url(#{name}-")
    # matplotlib's global style would otherwise apply to the whole page.
    svg = svg.replace("*{stroke-linejoin", f"#geometry-{name} *{{stroke-linejoin")
    svg = re.sub(
        r'<svg ([^>]*?)width="[^"]*" height="[^"]*"', rf'<svg id="geometry-{name}" \1', svg, count=1
    )
    svg = svg.replace("<svg ", '<svg aria-hidden="true" ', 1)
    for variable, light, _ in COLORS.values():
        svg = svg.replace(light, f"var({variable}, {light})")
    return "\n".join(line.rstrip() for line in svg.splitlines()) + "\n"


def write_svg(name: str, folder: Path = OUTPUT_DIR) -> Path:
    """Draw figure ``name`` and write it to ``folder``."""
    path = folder / f"{name}.svg"
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(RC | {"svg.hashsalt": name}):
        fig = FIGURES[name](THEMES["light"])
        fig.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
        plt.close(fig)
    path.write_text(themed_svg(path.read_text(encoding="utf-8"), name), encoding="utf-8")
    return path


def write_previews(name: str, folder: Path) -> None:
    """Write a light and a dark PNG of figure ``name`` to ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for theme_name, theme in THEMES.items():
        with plt.rc_context(RC):
            fig = FIGURES[name](theme)
            path = folder / f"{name}_{theme_name}.png"
            fig.savefig(path, dpi=170, facecolor=theme["paper"], bbox_inches="tight")
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", help=f"Figures to draw (default: {[*FIGURES]}).")
    parser.add_argument("--preview", type=Path, help="Write PNGs to this folder instead of SVGs.")
    args = parser.parse_args()
    for name in args.names or FIGURES:
        if args.preview:
            write_previews(name, args.preview)
        else:
            print(write_svg(name))


if __name__ == "__main__":
    main()
