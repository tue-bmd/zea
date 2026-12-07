"""Tests for the 3-D scan frustum detection in zea.tools.fit_scan_cone."""

import numpy as np
import pytest

from zea.tools.fit_scan_cone import detect_frustum_parameters


def make_frustum_mask(
    shape,
    apex,
    lateral_angle_limits,
    elevation_angle_limits,
    rho_max,
    spacing=(1.0, 1.0, 1.0),
    fan_of_sectors=False,
):
    """Boolean ``(z, x, y)`` mask of a scan frustum, as in a scan-converted volume.

    Args:
        shape: Volume shape ``(n_z, n_x, n_y)``.
        apex: Apex as a fractional voxel index ``(z, x, y)``; ``z`` may be negative.
        lateral_angle_limits: Lateral angle ``atan(x / z)`` limits in radians, along ``x``.
            With ``fan_of_sectors``, the limits of the in-plane angle
            ``atan(x / sqrt(y**2 + z**2))`` instead.
        elevation_angle_limits: Elevation angle ``atan(y / z)`` limits in radians, along ``y``.
        rho_max: Radius of the far cap, in units of ``spacing``.
        spacing: Voxel size along ``(z, x, y)``.
        fan_of_sectors: If True, model a fan of 2-D sectors tilted in elevation, where
            ``lateral_angle_limits`` bound the angle measured within each tilted plane. Its
            constant-depth cross-sections are pincushion-shaped instead of rectangular:
            narrowest in ``x`` at ``y = 0``.
    """
    z, x, y = [(np.arange(n) - a) * s for n, a, s in zip(shape, apex, spacing)]
    z, x, y = z[:, None, None], x[None, :, None], y[None, None, :]
    depth = np.maximum(z, 1e-9)
    in_plane_depth = np.sqrt(depth**2 + y**2) if fan_of_sectors else depth
    return (
        (z > 0)
        & (x >= in_plane_depth * np.tan(lateral_angle_limits[0]))
        & (x <= in_plane_depth * np.tan(lateral_angle_limits[1]))
        & (y >= depth * np.tan(elevation_angle_limits[0]))
        & (y <= depth * np.tan(elevation_angle_limits[1]))
        & (np.sqrt(z**2 + x**2 + y**2) <= rho_max)
    )


FRUSTUMS = {
    "symmetric": dict(
        shape=(60, 70, 64),
        apex=(0.0, 35.0, 32.0),
        lateral=(-0.6, 0.6),
        elevation=(-0.5, 0.5),
        rho=58,
    ),
    "apex_above_volume": dict(
        shape=(60, 70, 64),
        apex=(-4.0, 35.0, 32.0),
        lateral=(-0.6, 0.6),
        elevation=(-0.5, 0.5),
        rho=62,
    ),
    "asymmetric_off_centre": dict(
        shape=(60, 72, 64),
        apex=(-3.0, 40.5, 28.0),
        lateral=(-0.7, 0.5),
        elevation=(-0.4, 0.6),
        rho=60,
    ),
    # Wide sector in a tight volume: the edges reach the lateral borders well before the cap.
    "clipped_by_borders": dict(
        shape=(64, 60, 56),
        apex=(-2.0, 30.0, 28.0),
        lateral=(-0.8, 0.8),
        elevation=(-0.75, 0.75),
        rho=70,
    ),
}


@pytest.mark.parametrize("name", FRUSTUMS)
def test_detect_frustum_recovers_parameters(name):
    """The apex, angle ranges and depth of a synthetic frustum are recovered."""
    cfg = FRUSTUMS[name]
    mask = make_frustum_mask(
        cfg["shape"], cfg["apex"], cfg["lateral"], cfg["elevation"], cfg["rho"]
    )

    result = detect_frustum_parameters(mask)

    np.testing.assert_allclose(result["apex"], cfg["apex"], atol=1.0)
    np.testing.assert_allclose(result["lateral_angle_limits"], cfg["lateral"], atol=np.radians(1.5))
    np.testing.assert_allclose(
        result["elevation_angle_limits"], cfg["elevation"], atol=np.radians(1.5)
    )
    # rho_max is the farthest data voxel, which may lie below a volume that clips the cap.
    assert result["rlims"][1] <= cfg["rho"] + 1e-6
    assert result["rlims"][1] > cfg["rho"] - 2.0 or name == "clipped_by_borders"
    # The nearest data lies just below the apex, or in the first row if the apex is above it.
    assert result["rlims"][0] < max(0.0, -cfg["apex"][0]) + 1.5
    assert max(result["edge_rms"]) < 1.0
    assert result["apex_depth_spread"] < 1.5
    assert result["sector_type"] == "pyramid"
    np.testing.assert_allclose(result["edge_widening"], 0.0, atol=0.15)


def test_detect_frustum_physical_spacing():
    """With anisotropic voxels, angles and distances are returned in physical units."""
    spacing = (0.5e-3, 0.8e-3, 0.7e-3)
    apex = (-3.0, 30.0, 32.0)
    lateral, elevation, rho = (-0.6, 0.6), (-0.5, 0.5), 0.035
    mask = make_frustum_mask((76, 60, 64), apex, lateral, elevation, rho, spacing=spacing)

    result = detect_frustum_parameters(mask, spacing=spacing)

    # The faces pass through the centres of the outermost voxels, on average half a lateral
    # voxel inside the true boundary. With wide, shallow voxels this moves the apex down by
    # about 0.5 * 0.8 / 0.5 / tan(0.6) = 1.2 voxels.
    np.testing.assert_allclose(result["apex"], apex, atol=1.5)
    np.testing.assert_allclose(result["lateral_angle_limits"], lateral, atol=np.radians(1.5))
    np.testing.assert_allclose(result["elevation_angle_limits"], elevation, atol=np.radians(1.5))
    np.testing.assert_allclose(result["rlims"][1], rho, atol=2 * max(spacing))
    assert result["sector_type"] == "pyramid"


def test_detect_frustum_fan_of_sectors_gives_bounding_frustum():
    """For a fan of tilted 2-D sectors, the frustum spans the corner rays of the sector, and
    the sector is recognised as a fan."""
    in_plane, elevation = (-0.6, 0.6), (-0.5, 0.5)  # in_plane: angle within each tilted plane
    mask = make_frustum_mask(
        (60, 80, 64), (-2.0, 40.0, 32.0), in_plane, elevation, 60, fan_of_sectors=True
    )

    result = detect_frustum_parameters(mask)

    # In frustum terms, the sector is widest in x at the elevation extremes.
    corner = np.arctan(np.tan(in_plane[1]) / np.cos(elevation[1]))
    np.testing.assert_allclose(
        result["lateral_angle_limits"], (-corner, corner), atol=np.radians(1.5)
    )
    np.testing.assert_allclose(result["elevation_angle_limits"], elevation, atol=np.radians(1.5))
    # The lateral edges widen as 1 / cos(elevation), the elevation edges do not widen.
    assert result["sector_type"] == "fan"
    np.testing.assert_allclose(result["edge_widening"], (1.0, 0.0), atol=0.3)


def test_detect_frustum_other_sector_shapes_are_unknown():
    """A fan whose sectors lie in the elevation plane is neither of the known shapes."""
    mask = make_frustum_mask(
        (60, 80, 64), (-2.0, 40.0, 32.0), (-0.6, 0.6), (-0.5, 0.5), 60, fan_of_sectors=True
    )

    result = detect_frustum_parameters(mask.transpose(0, 2, 1))  # swap lateral and elevation

    assert result["sector_type"] == "unknown"
    np.testing.assert_allclose(result["edge_widening"], (0.0, 1.0), atol=0.3)


def test_detect_frustum_ignores_stray_voxels():
    """Voxels outside the sector are dropped with the largest connected component."""
    cfg = FRUSTUMS["apex_above_volume"]
    mask = make_frustum_mask(
        cfg["shape"], cfg["apex"], cfg["lateral"], cfg["elevation"], cfg["rho"]
    )
    clean = detect_frustum_parameters(mask)

    mask[2, 1, 1] = mask[30, 0, 0] = mask[5, 68, 2] = True  # far outside the sector
    noisy = detect_frustum_parameters(mask)

    for key in ("apex", "lateral_angle_limits", "elevation_angle_limits", "rlims"):
        np.testing.assert_allclose(noisy[key], clean[key])


@pytest.mark.parametrize(
    "mask, match",
    [
        (np.zeros((20, 20, 20), dtype=bool), "no data voxels"),
        (np.ones((20, 20), dtype=bool), "3-D"),
        # A box has parallel sides: there is no apex.
        (
            np.pad(np.ones((30, 20, 20), dtype=bool), ((2, 2), (5, 5), (5, 5))),
            "Failed to detect scan frustum",
        ),
    ],
)
def test_detect_frustum_raises(mask, match):
    """Detection fails loudly on volumes that do not contain a frustum."""
    with pytest.raises(ValueError, match=match):
        detect_frustum_parameters(mask)


def test_detect_frustum_rejects_upside_down_volume():
    """The apex must be at the top of the first axis."""
    cfg = FRUSTUMS["symmetric"]
    mask = make_frustum_mask(
        cfg["shape"], cfg["apex"], cfg["lateral"], cfg["elevation"], cfg["rho"]
    )
    with pytest.raises(ValueError):
        detect_frustum_parameters(mask[::-1])


@pytest.mark.parametrize("axis", [1, 2], ids=["lateral", "elevation"])
@pytest.mark.parametrize("sign", [-1, 1], ids=["negative", "positive"])
@pytest.mark.parametrize("clipped", [False, True], ids=["cap", "clipped"])
def test_detect_frustum_same_sign_slopes(axis, sign, clipped):
    """An off-axis sector need not straddle the depth axis in either projection."""
    shape = (72, 100, 100)
    apex = (-4.0, 50.0, 50.0)
    angles = tuple(np.arctan(sorted([sign * 0.5, sign * 1.0])))
    lateral, elevation = (angles, (-0.4, 0.4)) if axis == 1 else ((-0.4, 0.4), angles)
    rho = 100.0 if clipped else 66.0
    mask = make_frustum_mask(shape, apex, lateral, elevation, rho)
    result = detect_frustum_parameters(mask)
    # Fitting the outermost voxel centres insets the narrow sector's faces, shifting
    # their intersection by up to 1.5 depth voxels rather than the true geometric apex.
    np.testing.assert_allclose(result["apex"], apex, atol=1.5)
    np.testing.assert_allclose(result["lateral_angle_limits"], lateral, atol=np.radians(1.5))
    np.testing.assert_allclose(result["elevation_angle_limits"], elevation, atol=np.radians(1.5))
    assert max(result["edge_rms"]) < 1.0


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 0.0, -1.0])
def test_detect_frustum_rejects_invalid_spacing(axis, value):
    """Invalid spacing is rejected before it enters geometry fitting."""
    spacing = np.ones(3)
    spacing[axis] = value
    with pytest.raises(ValueError, match="three finite positive values"):
        detect_frustum_parameters(np.ones((20, 20, 20), dtype=bool), spacing=spacing)
