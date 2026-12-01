"""Resample scan-converted 3-D volumes onto the polar grid of their scan frustum.

Shared by the 3-D converters (:mod:`~zea.data.convert.cetus`, :mod:`~zea.data.convert.mitea`).
The scan frustum comes from :func:`zea.tools.fit_scan_cone.detect_frustum_parameters`, and the
polar grid follows the frustum convention of :func:`zea.display.frustum_convert_rtp2xyz`, so a
polar volume can be scan converted back with :func:`zea.display.scan_convert_3d`.
"""

from __future__ import annotations

import numpy as np

from zea import log
from zea.data.file import CustomElement, File


def cartesian_coordinates(shape, apex, spacing) -> np.ndarray:
    """Per-voxel ``[x, y, z]`` positions of a CETUS volume, with the apex at the origin.

    Args:
        shape: Volume shape ``(n_z, n_x, n_y)``.
        apex: Apex position ``(z, x, y)`` as a fractional voxel index.
        spacing: Voxel size along ``(z, x, y)`` in metres.

    Returns:
        Array of shape ``(n_z, n_x, n_y, 3)`` and type float32, in metres.
    """
    axes = [(np.arange(n) - a) * s for n, a, s in zip(shape, apex, spacing)]
    coordinates = np.empty((*shape, 3), dtype=np.float32)
    coordinates[..., 0] = axes[1][None, :, None]  # x: second axis
    coordinates[..., 1] = axes[2][None, None, :]  # y: third axis
    coordinates[..., 2] = axes[0][:, None, None]  # z: depth
    return coordinates


def _polar_grid_slabs(frustum, polar_shape, spacing, slab_size=16):
    """Yield radial slices, voxel indices and float32 coordinates with bounded temporaries."""
    n_rho, n_theta, n_phi = polar_shape
    rho = np.linspace(*frustum["rho_range"], n_rho)
    tan_theta = np.tan(np.linspace(*frustum["theta_range"], n_theta))[None, :, None]
    tan_phi = np.tan(np.linspace(*frustum["phi_range"], n_phi))[None, None, :]
    denominator = np.sqrt(1 + tan_theta**2 + tan_phi**2)
    apex = np.asarray(frustum["apex"], dtype=np.float64)
    for start in range(0, n_rho, slab_size):
        slab = slice(start, min(start + slab_size, n_rho))
        z = rho[slab, None, None] / denominator
        indices = np.empty((3, *z.shape), dtype=np.float64)
        coordinates = np.empty((*z.shape, 3), dtype=np.float32)
        # Fill final arrays directly, avoiding stacked float64 coordinate copies.
        for axis, component in ((0, z), (1, z * tan_theta), (2, z * tan_phi)):
            coordinates[..., (2, 0, 1)[axis]] = component
            np.divide(component, spacing[axis], out=indices[axis])
            indices[axis] += apex[axis]
        yield slab, indices, coordinates


def polar_grid(frustum, polar_shape, spacing):
    """Sample positions of a regular ``(rho, theta, phi)`` grid spanning a scan frustum.

    Uses the frustum convention of :func:`zea.display.frustum_convert_rtp2xyz`, so a volume
    sampled on this grid can be scan converted back with :func:`zea.display.scan_convert_3d`
    using the frustum's ``rho_range``, ``theta_range`` and ``phi_range``.

    Args:
        frustum (dict): Output of :func:`~zea.tools.fit_scan_cone.detect_frustum_parameters`,
            with ``rho_range`` in metres.
        polar_shape (tuple): Number of samples ``(n_rho, n_theta, n_phi)``.
        spacing: Voxel size along ``(z, x, y)`` in metres.

    Returns:
        Tuple of:
            - ``indices``: ``(3, n_rho, n_theta, n_phi)`` fractional voxel indices ``(z, x, y)``
              of the samples in the Cartesian volume, for :func:`scipy.ndimage.map_coordinates`.
            - ``coordinates``: ``(n_rho, n_theta, n_phi, 3)`` float32 ``[x, y, z]`` positions of
              the samples in metres, with the apex at the origin.
    """
    indices = np.empty((3, *polar_shape), dtype=np.float64)
    coordinates = np.empty((*polar_shape, 3), dtype=np.float32)
    for slab, slab_indices, slab_coordinates in _polar_grid_slabs(frustum, polar_shape, spacing):
        indices[:, slab] = slab_indices
        coordinates[slab] = slab_coordinates
    return indices, coordinates


def polar_volume(volume_db, frustum, polar_shape, spacing, name):
    """Resample a volume onto the polar grid of its scan frustum.

    Args:
        volume_db (np.ndarray): ``(z, x, y)`` volume in dB, with background at -60 dB.
        frustum (dict): Output of :func:`~zea.tools.fit_scan_cone.detect_frustum_parameters`.
        polar_shape (tuple): Number of samples ``(n_rho, n_theta, n_phi)``.
        spacing: Voxel size along ``(z, x, y)`` in metres.
        name (str): File name, for log messages.

    Returns:
        Tuple of the ``image_polar`` data entry and the custom elements of the
        ``polar_geometry`` group.
    """
    from scipy.ndimage import map_coordinates

    coordinates = np.empty((*polar_shape, 3), dtype=np.float32)
    values = np.empty(polar_shape, dtype=np.float32)
    for slab, indices, slab_coordinates in _polar_grid_slabs(frustum, polar_shape, spacing):
        coordinates[slab] = slab_coordinates
        map_coordinates(
            volume_db, indices, output=values[slab], order=1, mode="constant", cval=-60.0
        )
    np.clip(values, -60.0, 0.0, out=values)
    image_polar = {
        "values": values[np.newaxis, ...],  # (1, n_rho, n_theta, n_phi)
        "coordinates": coordinates,
    }

    polar_geometry = {
        "rho_range": ("m", "Radial range of image_polar, measured from the apex."),
        "theta_range": ("rad", "Azimuth range of image_polar, along x (second axis of image)."),
        "phi_range": ("rad", "Elevation range of image_polar, along y (third axis of image)."),
        "apex": ("voxel", "Estimated apex as a fractional (z, x, y) voxel index into image."),
    }
    custom = [
        CustomElement(
            name=element,
            data=np.asarray(frustum[element], dtype=np.float32),
            description=description,
            unit=unit,
            group_name="polar_geometry",
        )
        for element, (unit, description) in polar_geometry.items()
    ]
    custom.append(
        CustomElement(
            name="sector_type",
            data=frustum["sector_type"],
            description=(
                "Shape of the imaging sector: 'pyramid' if it is the frustum of image_polar, "
                "'fan' if it is a fan of 2-D azimuth sectors tilted in elevation, which the "
                "frustum encloses, so image_polar has empty regions at its theta edges, or "
                "'unknown'."
            ),
            unit="",
            group_name="polar_geometry",
        )
    )
    if frustum["sector_type"] == "unknown":
        log.warning(
            "%s: the scan sector is neither a pyramid nor a fan (edge widening %s).",
            name,
            frustum["edge_widening"],
        )
    return image_polar, custom


def validate_existing_output(output_path, polar_shape):
    """Reject incompatible existing files rather than silently skipping or overwriting them."""
    try:
        with File(output_path, "r") as existing:
            has_polar = "data/image_polar" in existing
            if polar_shape is None:
                if has_polar or "custom/polar_geometry" in existing:
                    raise ValueError("contains polar data, but Cartesian-only output was requested")
            else:
                expected = {
                    "data/image_polar/values": (1, *polar_shape),
                    "data/image_polar/coordinates": (*polar_shape, 3),
                    "custom/polar_geometry/rho_range": (2,),
                    "custom/polar_geometry/theta_range": (2,),
                    "custom/polar_geometry/phi_range": (2,),
                    "custom/polar_geometry/apex": (3,),
                    "custom/polar_geometry/sector_type": (),
                }
                for key, shape in expected.items():
                    if key not in existing or existing[key].shape != shape:
                        raise ValueError(
                            f"{key} is missing or does not have requested shape {shape}"
                        )
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Existing output {output_path} is incompatible: {exc}. "
            "Use a new output directory or explicitly regenerate this file."
        ) from exc
