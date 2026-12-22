"""Tests for the display module."""

import numpy as np
import pytest

from zea import display

from . import DEFAULT_TEST_SEED, backend_equality_check


@pytest.mark.parametrize(
    "size, resolution, order",
    [
        ((128, 32), None, 1),
        ((512, 512), 0.1, 1),
        ((40, 20, 20), None, 1),
        ((40, 20, 20), 0.5, 1),
        ((112, 112), None, 3),  # will use scipy ndimage for order > 1
    ],
)
@backend_equality_check(decimal=0, backends=["torch", "jax", "tensorflow"])
def test_scan_conversion(size, resolution, order):
    """Tests the scan_conversion function with random data."""
    import keras
    from keras import ops

    from zea import display

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    data = rng.standard_normal(size).astype(np.float32)

    rlims = (0, 100)
    theta_limits = np.deg2rad((-45, 45))

    if len(size) == 3:
        phi_limits = np.deg2rad((-20, 20))
        out, params = display.scan_convert_3d(
            data,
            rlims,
            theta_limits,
            phi_limits,
            resolution=resolution,
            order=order,
        )
    else:
        out, params = display.scan_convert_2d(
            data,
            rlims,
            theta_limits,
            resolution=resolution,
            order=order,
        )

    assert isinstance(params, dict), "params is not a dict"

    # Check that dtype was not changed
    assert ops.dtype(out) == ops.dtype(data), "output dtype is not the same as input dtype"

    out = ops.convert_to_numpy(out)

    # make sure outputs are not all nans or zeros
    assert not np.all(np.isnan(out)), "scan conversion is all nans"
    assert not np.all(out == 0), (
        f"scan conversion is all zeros for backend {keras.backend.backend()}"
    )
    out = np.nan_to_num(out, nan=0)
    return out


def test_scan_convert_in_process_smoke():
    """In-process smoke test for scan_convert_2d / scan_convert_3d.

    The parametrized ``test_scan_conversion`` runs inside per-backend subprocesses
    (via ``backend_equality_check``), which coverage tooling does not observe, so
    this plain in-process test ensures the scan-conversion code paths are covered.
    """
    rng = np.random.default_rng(DEFAULT_TEST_SEED)

    img2d = rng.standard_normal((32, 16)).astype(np.float32)
    out2d, params2d = display.scan_convert_2d(img2d, rlims=(0, 1), lateral_angle_limits=(-0.5, 0.5))
    assert isinstance(params2d, dict)
    assert np.asarray(out2d).ndim == 2

    # Exercise the alternative interpolation branches: order > 1 (scipy/CPU path)
    # and vectorize=False (ops.map path), in addition to the default vectorized path.
    out2d_order2, _ = display.scan_convert_2d(
        img2d, rlims=(0, 1), lateral_angle_limits=(-0.5, 0.5), order=2
    )
    assert np.asarray(out2d_order2).ndim == 2
    out2d_novec, _ = display.scan_convert_2d(
        img2d, rlims=(0, 1), lateral_angle_limits=(-0.5, 0.5), vectorize=False
    )
    assert np.asarray(out2d_novec).ndim == 2

    # distance_to_apex only relabels z in the extent, but keep the branch covered in-process too.
    _, params_apex = display.scan_convert_2d(
        img2d, rlims=(0.5, 1), lateral_angle_limits=(-0.5, 0.5), distance_to_apex=0.25
    )
    assert isinstance(params_apex, dict)

    vol3d = rng.standard_normal((16, 10, 10)).astype(np.float32)
    out3d, params3d = display.scan_convert_3d(
        vol3d, rlims=(0, 1), lateral_angle_limits=(-0.4, 0.4), elevation_angle_limits=(-0.4, 0.4)
    )
    assert isinstance(params3d, dict)
    assert np.asarray(out3d).ndim == 3


@pytest.mark.parametrize(
    "shape, limits",
    [
        ((32, 16), {"lateral_angle_limits": (-0.5, 0.5), "distance_to_apex": 0.25}),
        (
            (16, 10, 10),
            {
                "lateral_angle_limits": (-0.4, 0.4),
                "elevation_angle_limits": (-0.3, 0.3),
                "distance_to_apex": 0.25,
            },
        ),
    ],
)
def test_scan_convert_precomputed_coordinates_report_same_extent(shape, limits):
    """Precomputed coordinates give the same image and extent as computing them."""
    image = np.random.default_rng(DEFAULT_TEST_SEED).random(shape).astype(np.float32)
    limits = {"rlims": (0.5, 1), **limits}

    expected_image, expected = display.scan_convert(image, **limits)
    compute = (
        display.compute_scan_convert_2d_coordinates
        if image.ndim == 2
        else display.compute_scan_convert_3d_coordinates
    )
    coordinates, _ = compute(image.shape, **limits)
    out_image, params = display.scan_convert(image, coordinates=coordinates, **limits)

    np.testing.assert_array_equal(np.asarray(out_image), np.asarray(expected_image))
    np.testing.assert_allclose(np.asarray(params["extent"]), np.asarray(expected["extent"]))

    # Without limits there is nothing to report.
    _, params = display.scan_convert(image, coordinates=coordinates)
    assert params == {}


def test_frustum_conversions():
    """xyz_to_frustum inverts frustum_to_xyz, and the 2D pair matches elevation 0."""
    radius, polar, elevation = np.array([2.0]), np.array([0.3]), np.array([-0.2])
    x, y, z = display.frustum_to_xyz(radius=radius, lateral_angle=polar, elevation_angle=elevation)
    np.testing.assert_allclose(np.arctan2(x, z), polar)
    np.testing.assert_allclose(np.arctan2(y, z), elevation)
    np.testing.assert_allclose(np.sqrt(x**2 + y**2 + z**2), radius)
    back = display.xyz_to_frustum(
        x, y, z, lateral_angle_limits=(-0.5, 0.5), elevation_angle_limits=(-0.5, 0.5)
    )
    np.testing.assert_allclose(np.concatenate(back), [2.0, 0.3, -0.2])

    x2, z2 = display.frustum_to_xz(radius=radius, lateral_angle=polar)
    x3, _, z3 = display.frustum_to_xyz(radius, polar, np.zeros(1))
    np.testing.assert_allclose(np.concatenate([x2, z2]), np.concatenate([x3, z3]))
    back = display.xz_to_frustum(x2, z2, lateral_angle_limits=(-0.5, 0.5))
    np.testing.assert_allclose(np.concatenate(back), [2.0, 0.3])


def test_frustum_convert_deprecated_names():
    """The old frustum_convert_* functions keep their signatures and call the new ones."""
    radius, polar, elevation = np.array([2.0]), np.array([0.3]), np.array([-0.2])
    x, y, z = display.frustum_to_xyz(radius, polar, elevation)
    old = display.frustum_convert_rtp2xyz(rho=radius, theta=polar, phi=elevation)
    np.testing.assert_array_equal(np.concatenate(old), np.concatenate([x, y, z]))
    old = display.frustum_convert_xyz2rtp(x, y, z, theta_limits=(-0.5, 0.5), phi_limits=(-0.5, 0.5))
    new = display.xyz_to_frustum(x, y, z, (-0.5, 0.5), (-0.5, 0.5))
    np.testing.assert_array_equal(np.concatenate(old), np.concatenate(new))
    old = display.frustum_convert_rt2xz(rho=radius, theta=polar)
    np.testing.assert_array_equal(
        np.concatenate(old), np.concatenate(display.frustum_to_xz(radius, polar))
    )
    old = display.frustum_convert_xz2rt(x, z, theta_limits=(-1, 1))
    np.testing.assert_array_equal(
        np.concatenate(old), np.concatenate(display.xz_to_frustum(x, z, (-1, 1)))
    )


@pytest.mark.parametrize(
    "limits",
    [
        {"lateral_angle_limits": (0.4, -0.4), "elevation_angle_limits": (-0.3, 0.3)},
        {"lateral_angle_limits": (-0.4, 0.4), "elevation_angle_limits": (0.3, -0.3)},
    ],
)
def test_scan_convert_3d_rejects_descending_angles(limits):
    """Descending angles raise instead of masking out the whole volume."""
    vol3d = np.ones((16, 10, 10), dtype=np.float32)
    with pytest.raises(AssertionError, match="should be less than"):
        display.scan_convert_3d(vol3d, rlims=(0, 1), **limits)


def test_scan_convert_deprecated_range_names():
    """``rho_range``, ``theta_range`` and ``phi_range`` still work as aliases."""
    rng = np.random.default_rng(DEFAULT_TEST_SEED)

    img2d = rng.standard_normal((32, 16)).astype(np.float32)
    new, _ = display.scan_convert_2d(img2d, rlims=(0, 1), lateral_angle_limits=(-0.5, 0.5))
    old, _ = display.scan_convert_2d(img2d, rho_range=(0, 1), theta_range=(-0.5, 0.5))
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old))

    vol3d = rng.standard_normal((16, 10, 10)).astype(np.float32)
    new, _ = display.scan_convert_3d(
        vol3d, rlims=(0, 1), lateral_angle_limits=(-0.4, 0.4), elevation_angle_limits=(-0.3, 0.3)
    )
    old, _ = display.scan_convert(
        vol3d, rho_range=(0, 1), theta_range=(-0.4, 0.4), phi_range=(-0.3, 0.3)
    )
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old))

    with pytest.raises(TypeError, match="deprecated alias 'rho_range'"):
        display.scan_convert_2d(
            img2d, rlims=(0, 1), rho_range=(0, 1), lateral_angle_limits=(-0.5, 0.5)
        )

    # The polar round-trip helpers take the same alias. theta_range measured angles toward
    # -x, so it maps onto mirrored lateral_angle_limits that give the same image.
    cart = rng.random((40, 50)).astype(np.float32)
    new = display.cartesian_to_polar_matrix(cart, lateral_angle_limits=(-0.6, 0.3))
    old = display.cartesian_to_polar_matrix(cart, theta_range=(-0.3, 0.6))
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old))
    new = display.polar_to_cartesian_matrix(cart, (40, 50), lateral_angle_limits=(-0.6, 0.3))
    old = display.polar_to_cartesian_matrix(cart, (40, 50), theta_range=(0.6, -0.3))
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old))
    kwargs = dict(output_size=(40, 50), find_scan_cone=False)
    new = display.inverse_scan_convert_2d(cart, lateral_angle_limits=(-0.6, 0.3), **kwargs)
    old = display.inverse_scan_convert_2d(cart, theta_range=(-0.3, 0.6), **kwargs)
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old))
    with pytest.raises(TypeError, match="deprecated alias 'theta_range'"):
        display.cartesian_to_polar_matrix(
            cart, lateral_angle_limits=(-0.3, 0.6), theta_range=(-0.3, 0.6)
        )

    # Old code passed theta_range by position; it keeps its slot, so it is still mirrored.
    new = display.cartesian_to_polar_matrix(cart, lateral_angle_limits=(-0.6, 0.3))
    old = display.cartesian_to_polar_matrix(cart, 0.0, None, None, None, (-0.3, 0.6))
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old))
    new = display.polar_to_cartesian_matrix(cart, (40, 50), lateral_angle_limits=(-0.6, 0.3))
    old = display.polar_to_cartesian_matrix(cart, (40, 50), None, None, (0.6, -0.3))
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old))
    new = display.polar_to_cartesian_coordinates((40, 50), 40, 50, lateral_angle_limits=(-0.6, 0.3))
    by_keyword = display.polar_to_cartesian_coordinates(
        (40, 50), n_r=40, n_lateral_angles=50, lateral_angle_limits=(-0.6, 0.3)
    )
    np.testing.assert_array_equal(np.asarray(new), np.asarray(by_keyword))
    old_keywords = display.polar_to_cartesian_coordinates(
        (40, 50), n_rho=40, n_theta=50, lateral_angle_limits=(-0.6, 0.3)
    )
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old_keywords))
    with pytest.raises(TypeError, match="deprecated alias 'n_rho'"):
        display.polar_to_cartesian_coordinates((40, 50), 40, 50, n_rho=40)
    old = display.polar_to_cartesian_coordinates((40, 50), 40, 50, None, None, (0.6, -0.3))
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old))
    new = display.inverse_scan_convert_2d(cart, lateral_angle_limits=(-0.6, 0.3), **kwargs)
    old = display.inverse_scan_convert_2d(cart, 0.0, (-0.3, 0.6), **kwargs)
    np.testing.assert_array_equal(np.asarray(new), np.asarray(old))


def test_cartesian_to_polar_matrix_angles_are_positive_toward_plus_x():
    """Polar columns run from lateral_angle_limits[0] toward +x, as in scan_convert_2d."""
    height, width, apex_x = 120, 241, 120.0
    xx = np.broadcast_to(np.arange(width, dtype=np.float32), (height, width))
    lateral = xx - apex_x  # each pixel holds its signed x
    lateral_angle_limits = (-0.2, 0.8)  # asymmetric: wider on the +x side
    polar = np.asarray(
        display.cartesian_to_polar_matrix(
            lateral,
            tip=(apex_x, 0.0),
            r_max=100.0,
            lateral_angle_limits=lateral_angle_limits,
            polar_shape=(101, 11),
        )
    )
    r = np.linspace(0, 100, 101)[:, None]
    theta = np.linspace(*lateral_angle_limits, 11)[None, :]
    np.testing.assert_allclose(polar, r * np.sin(theta), atol=1e-3)


def test_cartesian_to_polar_matrix_inverts_scan_convert_2d():
    """cartesian_to_polar_matrix undoes scan_convert_2d with the same lateral_angle_limits."""
    rlims, lateral_angle_limits = (0.0, 100.0), (-0.3, 0.7)
    n_r, n_lateral_angles = 101, 41
    theta = np.linspace(*lateral_angle_limits, n_lateral_angles, dtype=np.float32)
    polar = np.broadcast_to(theta, (n_r, n_lateral_angles)).copy()  # each column holds its angle

    cart, info = display.scan_convert_2d(
        polar, rlims, lateral_angle_limits, resolution=0.5, fill_value=np.nan
    )
    resolution = float(info["resolution"])
    apex_column = -float(info["extent"][0]) / resolution
    back = display.cartesian_to_polar_matrix(
        np.nan_to_num(np.asarray(cart)),
        tip=(apex_column, 0.0),
        r_max=rlims[1] / resolution,
        lateral_angle_limits=lateral_angle_limits,
        polar_shape=(n_r, n_lateral_angles),
    )
    # Away from the apex and the cone edges, where interpolation mixes in the fill value
    np.testing.assert_allclose(np.asarray(back)[20:90, 2:-2], polar[20:90, 2:-2], atol=0.02)


def create_radial_pattern(size):
    """Creates a radial pattern for testing scan conversion."""
    x, y = np.meshgrid(np.linspace(-1, 1, size[0]), np.linspace(-1, 1, size[1]))
    r = np.sqrt(x**2 + y**2)
    image = np.exp(-(r**2))
    return image.astype("float32")


def create_concentric_rings(size):
    """Creates a ring pattern for testing scan conversion."""
    x, y = np.meshgrid(np.linspace(-1, 1, size[0]), np.linspace(-1, 1, size[1]))
    r = np.sqrt(x**2 + y**2)
    image = np.sin(10 * r) ** 2
    return image.astype("float32")


@pytest.mark.parametrize(
    "size, pattern_creator, allowed_error, angle",
    [
        ((200, 200), "create_radial_pattern", 0.001, None),
        ((100, 333), "create_radial_pattern", 0.001, None),
        ((200, 200), "create_concentric_rings", 0.1, None),
        ((100, 333), "create_concentric_rings", 0.1, None),
        ((200, 200), "create_radial_pattern", 0.001, np.deg2rad(30)),
    ],
)
@backend_equality_check(decimal=2)
def test_scan_conversion_and_inverse(size, pattern_creator, allowed_error, angle):
    """Tests the scan_conversion function with structured test patterns and
    inverts the data with inverse_scan_convert_2d.

    Note:
        The allowed_error is set to 0.1 for concentric rings because the MSE is
        expected to be higher due to the nature of the pattern.
    """
    from keras import ops

    from zea import display

    # data range is [0, 1] and type is float32
    if pattern_creator == "create_radial_pattern":
        polar_data = create_radial_pattern(size)
    elif pattern_creator == "create_concentric_rings":
        polar_data = create_concentric_rings(size)
    else:
        raise ValueError("Unknown pattern creator")

    rlims = (0, 100)

    lateral_angle_limits = np.deg2rad((-45, 45))

    # Scan convert
    cartesian_data, _ = display.scan_convert_2d(polar_data, rlims, lateral_angle_limits)

    # Inverse scan convert
    cartesian_data_inv = display.inverse_scan_convert_2d(
        cartesian_data,
        output_size=polar_data.shape,
        find_scan_cone=False,
        lateral_angle_limits=lateral_angle_limits,
    )
    cartesian_data_inv = ops.convert_to_numpy(cartesian_data_inv)

    mean_squared_error = ((polar_data - cartesian_data_inv) ** 2).mean()

    assert mean_squared_error < allowed_error, f"MSE is too high: {mean_squared_error:.4f}"

    return cartesian_data_inv


@pytest.mark.parametrize(
    "size, pattern_creator, allowed_error",
    [
        ((200, 200), "create_radial_pattern", 0.0015),
        ((100, 333), "create_radial_pattern", 0.0015),
        ((200, 200), "create_concentric_rings", 0.1),
        ((100, 333), "create_concentric_rings", 0.1),
    ],
)
@backend_equality_check(decimal=2)
def test_scan_conversion_and_inverse_padded(size, pattern_creator, allowed_error):
    """Tests the scan_conversion function with structured test patterns and
    inverts the data with inverse_scan_convert_2d. In this case, the scan cone is
    padded such that it is no longer centered and cropped. find_scan_cone=True is
    used to automatically crop and center the scan cone.
    """
    from keras import ops

    from zea import display

    if pattern_creator == "create_radial_pattern":
        polar_data = create_radial_pattern(size)
    elif pattern_creator == "create_concentric_rings":
        polar_data = create_concentric_rings(size)
    else:
        raise ValueError("Unknown pattern creator")

    rlims = (0, 100)
    lateral_angle_limits = np.deg2rad((-45, 45))

    cartesian_data, _ = display.scan_convert_2d(polar_data, rlims, lateral_angle_limits)
    cartesian_data = ops.convert_to_numpy(cartesian_data)

    # now pad the cartesian image and test with find_scan_cone=True
    left_padding = ops.zeros((ops.shape(cartesian_data)[0], 20))
    cartesian_data_padded = ops.concatenate([left_padding, cartesian_data], axis=1)
    top_padding = ops.zeros((20, ops.shape(cartesian_data_padded)[1]))
    cartesian_data_padded = ops.concatenate([top_padding, cartesian_data_padded], axis=0)
    cartesian_data_inv = display.inverse_scan_convert_2d(
        cartesian_data_padded, output_size=polar_data.shape, find_scan_cone=True, image_range=(0, 1)
    )
    cartesian_data_inv = ops.convert_to_numpy(cartesian_data_inv)
    mean_squared_error = ((polar_data - cartesian_data_inv) ** 2).mean()

    assert mean_squared_error < allowed_error, f"MSE is too high: {mean_squared_error:.4f}"

    return cartesian_data_inv


@backend_equality_check()
def test_polar_to_cartesian_matrix_roundtrip():
    """polar_to_cartesian_matrix is a faithful inverse of cartesian_to_polar_matrix.

    Unlike scan_convert_2d (which fits the cone bounding box into the output), it pins the
    apex at ``tip`` on a full-size canvas, so a forward/inverse round-trip reconstructs the
    original frame at its original position and scale. Uses an *asymmetric* lateral_angle_limits to
    guard against an angular shift or a mirror: both directions take the same lateral_angle_limits.
    """
    from keras import ops

    from zea import display

    height, width = 220, 300
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    apex_x, apex_y = 170.0, 30.0
    # The lateral angle atan(x / z), positive toward +x (increasing column index).
    r = np.sqrt((xx - apex_x) ** 2 + (yy - apex_y) ** 2)
    theta = np.arctan2(xx - apex_x, yy - apex_y)
    theta_min, theta_max = -0.3, 0.6  # asymmetric cone
    mask = (theta > theta_min) & (theta < theta_max) & (r < 180)
    blob = np.exp(-(((xx - 150) / 12) ** 2 + ((yy - 150) / 12) ** 2))  # off-centre marker
    image = np.where(mask, 0.3 + blob, 0.0).astype("float32")

    polar = display.cartesian_to_polar_matrix(
        ops.convert_to_tensor(image),
        tip=(apex_x, apex_y),
        r_max=180.0,
        lateral_angle_limits=(theta_min, theta_max),
    )
    back = display.polar_to_cartesian_matrix(
        polar,
        (height, width),
        tip=(apex_x, apex_y),
        r_max=180.0,
        lateral_angle_limits=(theta_min, theta_max),
    )
    back = np.nan_to_num(ops.convert_to_numpy(back))

    assert back.shape == (height, width)
    # Faithful reconstruction inside the cone (residual is double-resampling blur).
    assert np.abs(back - image)[mask].mean() < 0.1
    # The off-centre marker returns to its location (an angular shift would move it).
    by, bx = np.unravel_index(np.argmax(back), back.shape)
    assert abs(by - 150) < 12 and abs(bx - 150) < 12

    return back


@pytest.mark.parametrize(
    "size, dynamic_range",
    [
        ((2, 1, 128, 32), (-30, -5)),
        ((512, 512), None),
        ((1, 128, 32), None),
    ],
)
def test_converting_to_image(size, dynamic_range):
    """Test converting to image functions"""
    # create random data between dynamic range
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    if dynamic_range is None:
        _dynamic_range = (-60, 0)
    else:
        _dynamic_range = dynamic_range

    data = rng.standard_normal(size) * (_dynamic_range[1] - _dynamic_range[0]) + _dynamic_range[0]
    _data = display.to_8bit(data, dynamic_range, pillow=False)
    assert np.all(np.logical_and(_data >= 0, _data <= 255))
    assert _data.dtype == "uint8"


@pytest.mark.parametrize(
    "dtype, order",
    [
        ("float16", 0),
        ("float16", 1),
        ("float16", 2),
        ("float32", 0),
        ("float32", 1),
        ("float32", 2),
    ],
)
@backend_equality_check(decimal=2)
def test_map_coordinates_dtype(dtype, order):
    """Test map_coordinates with different data types and interpolation orders.

    This test verifies that map_coordinates works correctly with float16 and float32
    inputs across different interpolation orders.
    """
    from keras import ops

    from zea import display

    # Create a simple 2D test image
    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image = rng.random((32, 32)).astype(dtype)

    # Create simple coordinates for interpolation
    # Sample points at fractional positions to test interpolation
    coords = np.array(
        [
            [15.5, 16.2, 20.1, 10.3],  # y coordinates
            [15.5, 14.8, 18.7, 12.9],  # x coordinates
        ],
        dtype="float32",
    )

    # Convert to ops tensors
    image_tensor = ops.convert_to_tensor(image)
    coords_tensor = ops.convert_to_tensor(coords)

    # Perform map_coordinates
    result = display.map_coordinates(
        image_tensor, coords_tensor, order=order, fill_mode="constant", fill_value=0.0
    )

    # Convert result to numpy for assertions
    result_np = ops.convert_to_numpy(result)

    # Basic sanity checks
    assert result_np.shape == (4,), f"Expected shape (4,), got {result_np.shape}"
    assert not np.any(np.isnan(result_np)), "Result contains NaN values"
    assert not np.all(result_np == 0), "Result is all zeros (likely failed)"

    # The output dtype should always match the input dtype
    assert result_np.dtype == np.dtype(dtype), (
        f"Expected output dtype {dtype}, got {result_np.dtype}"
    )

    # Verify interpolated values are within reasonable range
    assert np.all(result_np >= 0) and np.all(result_np <= 1), (
        f"Interpolated values out of expected range [0, 1]: {result_np}"
    )

    return result_np


@pytest.mark.parametrize(
    "image_mode, num_masks, alpha, use_colors",
    [
        ("L", 1, 0.5, False),  # grayscale image, single mask
        ("RGB", 2, 0.3, False),  # RGB image, two masks, default colors
        ("L", 3, 1.0, True),  # custom colors for all masks
        ("L", 1, 0.0, False),  # alpha=0 → no overlay painted
    ],
)
def test_overlay_masks(image_mode, num_masks, alpha, use_colors):
    """Test overlay_masks composites masks onto an image correctly."""
    from PIL import Image

    from zea.display import overlay_masks

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    h, w = 64, 64

    img_arr = rng.integers(0, 255, (h, w) if image_mode == "L" else (h, w, 3), dtype=np.uint8)
    image = Image.fromarray(img_arr, mode=image_mode)

    # Build binary masks — each mask covers a distinct quarter of the image
    masks = []
    for i in range(num_masks):
        m = np.zeros((h, w), dtype=np.uint8)
        m[: h // 2, : w // 2] = 255
        masks.append(Image.fromarray(m, mode="L"))

    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)][:num_masks] if use_colors else None

    result = overlay_masks(image, masks, alpha=alpha, colors=colors)

    assert isinstance(result, Image.Image), "Result should be a PIL Image"
    assert result.mode == "RGB", f"Result mode should be RGB, got {result.mode}"
    assert result.size == (w, h), f"Result size mismatch: {result.size} != {(w, h)}"

    result_arr = np.array(result)

    # The unmasked region (bottom-right quarter) should be unchanged from the base image
    base_rgb = np.array(image.convert("RGB"))
    np.testing.assert_array_equal(
        result_arr[h // 2 :, w // 2 :],
        base_rgb[h // 2 :, w // 2 :],
        err_msg="Unmasked region was modified",
    )

    if alpha > 0:
        # At least some pixels in the masked region should differ from the base
        masked_region_changed = not np.array_equal(
            result_arr[: h // 2, : w // 2], base_rgb[: h // 2, : w // 2]
        )
        assert masked_region_changed, "Masked region should differ from base image when alpha > 0"


def test_overlay_masks_ndarray_inputs():
    """Test overlay_masks accepts ndarray image and ndarray masks (non-PIL inputs)."""
    from zea.display import overlay_masks

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    h, w = 64, 64

    # Pass raw ndarrays instead of PIL Images to exercise the conversion branches
    image_arr = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    mask_arr = np.zeros((h, w), dtype=np.uint8)
    mask_arr[: h // 2, : w // 2] = 255

    result = overlay_masks(image_arr, [mask_arr], alpha=0.5)

    assert isinstance(result, __import__("PIL").Image.Image), "Result should be a PIL Image"
    assert result.mode == "RGB"
    assert result.size == (w, h)


def test_overlay_masks_non_L_mask():
    """Test overlay_masks converts non-'L' mode PIL masks to 'L' mode."""
    from PIL import Image

    from zea.display import overlay_masks

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    h, w = 64, 64

    image = Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), mode="RGB")

    # Create an RGB mask (mode != "L") to trigger the mask.convert("L") branch
    mask_arr = np.zeros((h, w, 3), dtype=np.uint8)
    mask_arr[: h // 2, : w // 2] = 255
    mask_rgb = Image.fromarray(mask_arr, mode="RGB")

    result = overlay_masks(image, [mask_rgb], alpha=0.5)

    assert isinstance(result, Image.Image)
    assert result.mode == "RGB"
    assert result.size == (w, h)


def _speckle(rng, size=(128, 128), scale=1.0):
    """Log-compressed fully developed speckle, i.e. a log-Rayleigh distributed image (dB)."""
    return 20 * np.log10(rng.rayleigh(scale, size))


def _quantile_error(image, reference, n_levels=100):
    """Largest difference between the quantile functions of two images (dB)."""
    levels = np.linspace(0, 1, n_levels)
    return np.abs(np.quantile(image, levels) - np.quantile(reference, levels)).max()


# The matching variations of the paper, as keyword arguments to `histogram_match`.
MATCHES = {"partial": {"mode": "partial"}, "full": {}, "exact": {"n_bins": "all"}}
MONOTONE_MATCHES = {name: MATCHES[name] for name in ("full", "exact")}


def test_histogram_match_all_levels_matches_skimage():
    """One level per pixel is rank transport, i.e. skimage's match_histograms.

    ``match_histograms`` bins with ``np.unique`` for anything but integer dtype, which on dB
    floats is one bin per pixel, i.e. the limit ``n_bins="all"`` asks for.
    """
    from skimage.exposure import match_histograms

    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = _speckle(rng, scale=0.1), _speckle(rng, scale=1.0)

    matched = histogram_match(image, reference, n_bins="all")

    np.testing.assert_allclose(matched, match_histograms(image, reference))
    # Rank transport reproduces the reference distribution exactly, not just closely.
    np.testing.assert_allclose(np.sort(matched.ravel()), np.sort(reference.ravel()))


@pytest.mark.parametrize("kwargs", MATCHES.values(), ids=MATCHES)
def test_histogram_match_is_monotone(kwargs):
    """Every variation is a monotone map, so the ranking of pixel values is preserved."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = _speckle(rng, scale=0.1), _speckle(rng, scale=1.0)

    matched = histogram_match(image, reference, **kwargs)

    assert matched.shape == image.shape
    order = np.argsort(image.ravel())
    assert np.all(np.diff(matched.ravel()[order]) >= 0)


@pytest.mark.parametrize("kwargs", MONOTONE_MATCHES.values(), ids=MONOTONE_MATCHES)
def test_histogram_match_reproduces_distribution(kwargs):
    """A full match reproduces the reference distribution, at any number of levels."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    # Differently sized: only the distributions are compared, not the pixels pairwise.
    image = _speckle(rng, size=(128, 128), scale=0.1)
    reference = _speckle(rng, size=(64, 96), scale=1.0)

    matched = histogram_match(image, reference, allow_unequal_shapes=True, **kwargs)

    assert _quantile_error(image, reference) > 10, "Unmatched images should differ a lot"
    assert _quantile_error(matched, reference) < 0.5


def test_histogram_match_partial_recovers_known_transform():
    """A partial (affine) match undoes a scale and offset applied to the reference."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    reference = _speckle(rng)
    image = (reference - 3.0) / 2.0  # e.g. a square law detector, doubled after compression

    matched = histogram_match(image, reference, mode="partial")

    np.testing.assert_allclose(matched, reference)


def test_histogram_match_partial_preserves_ssnr():
    """The partial match matches mean and variance, hence the sSNR, of the fitted region."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = _speckle(rng, scale=0.1), _speckle(rng, scale=1.0)
    # Compounding-like: a different distribution shape, not just a shifted or scaled one.
    image = 0.5 * (image + _speckle(rng, scale=0.1))

    roi = np.zeros(image.shape, dtype=bool)
    roi[32:96, 32:96] = True
    matched = histogram_match(image, reference, mode="partial", roi=roi)

    assert matched[roi].mean() == pytest.approx(reference[roi].mean())
    assert matched[roi].std() == pytest.approx(reference[roi].std())
    # Shape differences remain: that is what a full match is for.
    assert _quantile_error(matched[roi], reference[roi]) > 1


@pytest.mark.parametrize("kwargs", MONOTONE_MATCHES.values(), ids=MONOTONE_MATCHES)
def test_histogram_match_roi_is_fit_on_roi_and_extends_linearly(kwargs):
    """With an ROI the fit uses only that region, and brighter pixels stay brighter."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = _speckle(rng, scale=0.1), _speckle(rng, scale=1.0)

    roi = np.zeros(image.shape, dtype=bool)
    roi[32:96, 32:96] = True
    # A point target outside the ROI, brighter than any speckle pixel in it.
    image[10, 10] = image[roi].max() + 20

    matched = histogram_match(image, reference, roi=roi, **kwargs)

    assert _quantile_error(matched[roi], reference[roi]) < 0.5
    # Linear extension rather than clipping: the point target remains the brightest pixel.
    assert matched[10, 10] > matched[roi].max()


@pytest.mark.parametrize("kwargs", MATCHES.values(), ids=MATCHES)
def test_histogram_match_ignores_dead_pixels(kwargs):
    """The log(0) sentinel neither anchors the mapping nor turns into a bright pixel."""
    from zea.display import EXCLUDE_BELOW, histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = _speckle(rng, scale=0.1), _speckle(rng, scale=1.0)

    # Two images with the same valid pixels, differing only in how the invalid ones are
    # marked: NaN (always excluded) versus zea's log_compress sentinel for zeros.
    image[:2] = np.nan
    dead = image.copy()
    dead[:2] = 20 * np.log10(1e-16)

    matched = histogram_match(image, reference, **kwargs)
    matched_dead = histogram_match(dead, reference, **kwargs)

    np.testing.assert_allclose(matched_dead[2:], matched[2:])
    assert np.all(np.isnan(matched[:2])), "Non-finite pixels should be passed through"
    # Passed through rather than mapped: a fitted slope below one would otherwise lift the
    # sentinel out of the bottom of the range and into the displayed one.
    np.testing.assert_array_equal(matched_dead[:2], dead[:2])
    assert np.all(matched_dead[:2] < EXCLUDE_BELOW), "Sentinel pixels should stay below the floor"


@pytest.mark.parametrize("kwargs", MATCHES.values(), ids=MATCHES)
def test_histogram_match_dead_pixels_survive_a_shrinking_transform(kwargs):
    """Dead pixels are passed through rather than carried along by the mapping.

    Fitting without them leaves where the mapping would put them arbitrary. An image whose
    dB range is wider than the reference's gets compressed onto it, and a sentinel left in
    the mapping's hands is compressed along with it, into the middle of the displayed range.
    The two log-Rayleigh images of the test above have near-equal spread, so their mapping
    barely scales and hides this.
    """
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = 4 * _speckle(rng), 0.2 * _speckle(rng)
    sentinel = 20 * np.log10(1e-16)
    image[:2] = sentinel

    matched = histogram_match(image, reference, **kwargs)

    assert np.ptp(matched[2:]) < 0.2 * np.ptp(image[2:]), "Test premise: a shrinking transform"
    np.testing.assert_array_equal(matched[:2], sentinel)


@pytest.mark.parametrize("kwargs", MATCHES.values(), ids=MATCHES)
def test_histogram_match_ignores_dead_reference_pixels(kwargs):
    """Dead pixels in the reference do not enter the transform being fitted either."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = _speckle(rng, scale=0.1), _speckle(rng, scale=1.0)

    dead = reference.copy()
    dead[:2] = np.nan  # e.g. the fill value of a scan conversion
    dead[2:4] = 20 * np.log10(1e-16)

    matched = histogram_match(image, reference[4:], allow_unequal_shapes=True, **kwargs)
    matched_dead = histogram_match(image, dead, **kwargs)

    np.testing.assert_allclose(matched_dead, matched)


@pytest.mark.parametrize("kwargs", MATCHES.values(), ids=MATCHES)
def test_histogram_match_exclude_below_follows_the_scale(kwargs):
    """Data on another scale marks its dead pixels elsewhere, and says so."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    # Envelope data rather than dB: the sentinel of an unmeasured pixel is an exact zero,
    # which the dB default (-300) lets straight into the fit.
    image, reference = rng.rayleigh(0.1, (128, 128)), rng.rayleigh(1.0, (128, 128))
    image[:2] = 0.0

    matched = histogram_match(image, reference, exclude_below=0.0, **kwargs)
    expected = histogram_match(image[2:], reference, allow_unequal_shapes=True, **kwargs)

    np.testing.assert_allclose(matched[2:], expected)
    np.testing.assert_array_equal(matched[:2], 0.0)
    # Left to the default, the zeros anchor the bottom of the mapping and are carried up
    # with it, into the range the measured pixels are displayed in.
    included = histogram_match(image, reference, **kwargs)
    assert np.all(included[:2] >= matched[2:].min())


@pytest.mark.parametrize("kwargs", MATCHES.values(), ids=MATCHES)
def test_histogram_match_exclude_below_none_excludes_nothing(kwargs):
    """None keeps every finite pixel, however far below the dB sentinel it sits."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = _speckle(rng, scale=0.1), _speckle(rng, scale=1.0)
    image[:2] = -400.0

    matched = histogram_match(image, reference, exclude_below=None, **kwargs)

    assert np.all(matched[:2] != image[:2]), "Every finite pixel should be transformed"
    # Transformed as the darkest pixels of the image, hence still the darkest of the match.
    assert matched[:2].max() < matched[2:].min()


def test_histogram_match_extension_is_bounded_for_clipped_images():
    """An image piled up on its clipping floor collapses knots; the extension stays sane."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image = np.clip(_speckle(rng, scale=0.1), -20, None)  # ~40% of the pixels on the floor
    reference = _speckle(rng, scale=1.0)

    roi = np.zeros(image.shape, dtype=bool)
    roi[32:96, 32:96] = True
    assert (image[roi] == -20).mean() > 0.1, "Test premise: an atom at the bottom of the ROI"
    image[0, 0] = -30.0  # a dark pixel 10 dB below the atom the bottom knot collapses onto

    matched = histogram_match(image, reference, roi=roi)

    assert np.isfinite(matched).all()
    # Extending with the secant across the atom would send this pixel hundreds of dB down
    # instead of the ~10 dB the input is below the floor it was clipped to.
    floor = matched[image == -20].min()
    assert floor - 50 < matched[0, 0] < floor


def test_histogram_match_accepts_tensors():
    """Tensor images and masks are accepted, like elsewhere in this module."""
    from keras import ops

    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = _speckle(rng, scale=0.1), _speckle(rng, scale=1.0)
    roi = np.zeros(image.shape, dtype=bool)
    roi[32:96, 32:96] = True

    expected = histogram_match(image, reference, roi=roi)
    matched = histogram_match(
        ops.convert_to_tensor(image),
        ops.convert_to_tensor(reference),
        roi=ops.convert_to_tensor(roi),
    )

    np.testing.assert_allclose(matched, expected, rtol=1e-6)


def test_histogram_match_invalid_arguments():
    """Unknown modes, bin counts and too small fitting regions raise informative errors."""
    from zea.display import histogram_match

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    image, reference = _speckle(rng, size=(8, 8)), _speckle(rng, size=(8, 8))

    with pytest.raises(ValueError, match="Unknown mode"):
        histogram_match(image, reference, mode="adaptive")

    with pytest.raises(ValueError, match="Invalid n_bins"):
        histogram_match(image, reference, n_bins="every")

    with pytest.raises(ValueError, match="Too few valid pixels"):
        histogram_match(image, reference, n_bins=256)

    # An roi has to index the images, not merely broadcast against them: a bare row would
    # otherwise silently select a fitting region nobody asked for.
    with pytest.raises(ValueError, match="roi shape"):
        histogram_match(image, reference, mode="partial", roi=np.ones(8, dtype=bool))

    # Matching against a reference of another shape is well defined, but has to be asked for.
    with pytest.raises(ValueError, match="does not match reference shape"):
        histogram_match(image, reference[:4], mode="partial")
    histogram_match(image, reference[:4], mode="partial", allow_unequal_shapes=True)

    # Fitting a transform needs something to fit: an image of one value has no distribution.
    flat, speckle = np.zeros((32, 32)), _speckle(rng, size=(32, 32))
    for kwargs in MATCHES.values():
        with pytest.raises(ValueError, match="the same value"):
            histogram_match(flat, speckle, **kwargs)


@backend_equality_check(decimal=6)
def test_scan_convert_2d_distance_to_apex_only_relabels_z_extent():
    """``distance_to_apex`` reports z as a depth below the transducer rather than from
    the apex rho is measured from. It must not touch the image itself."""
    from keras import ops

    from zea import display

    rng = np.random.default_rng(DEFAULT_TEST_SEED)
    img = rng.standard_normal((64, 32)).astype(np.float32)
    rlims, lateral_angle_limits = (0.055, 0.14), (-0.4, 0.4)
    distance_to_apex = 0.05

    apex, params_apex = display.scan_convert_2d(img, rlims, lateral_angle_limits)
    shifted, params_shifted = display.scan_convert_2d(
        img, rlims, lateral_angle_limits, distance_to_apex=distance_to_apex
    )

    np.testing.assert_array_equal(ops.convert_to_numpy(apex), ops.convert_to_numpy(shifted))
    extent_apex = ops.convert_to_numpy(params_apex["extent"])
    extent_shifted = ops.convert_to_numpy(params_shifted["extent"])
    np.testing.assert_allclose(extent_shifted[4:], extent_apex[4:] - distance_to_apex, atol=1e-9)
    # Lateral position is shared by both frames: the apex sits directly below x = 0.
    np.testing.assert_array_equal(extent_shifted[:4], extent_apex[:4])

    # The reported extent is pure geometry, so every backend must agree on it exactly.
    return extent_shifted


@pytest.mark.parametrize("i, j", [(0, 64), (60, 30), (255, 100), (200, 127)])
@backend_equality_check(decimal=3)
def test_scan_conversion_lands_where_the_grid_says_it_should(i, j):
    """End-to-end frame check for curved probes: a point at polar index ``(i, j)`` must
    scan-convert to the physical position ``Parameters.grid[i, j]`` reports for it, read
    back through ``Parameters.extent_imshow``.

    This ties the three places ``distance_to_apex`` is applied — the polar grid, the
    scan-conversion ``rlims``, and the reported extent — to a single observable, so any
    one of them drifting into the wrong frame fails here. The deepest indices also pin
    the radial endpoint: ``rlims`` must describe the radius of the *last* sample, not
    one sample past it, or the sector stretches with depth.
    """
    from keras import ops

    from zea import Parameters, display
    from zea.probes import create_curved_probe_geometry

    radius = 49.57e-3
    parameters = Parameters(
        probe_geometry=create_curved_probe_geometry(n_el=128, pitch=0.508e-3, radius=radius),
        grid_type="polar",
        lateral_angle_limits=(-0.4, 0.4),
        zlims=(0.005, 0.09),
        grid_size_z=256,
        grid_size_x=128,
        center_frequency=3.5e6,
        sampling_frequency=20e6,
        n_ax=4096,
    )
    assert parameters.distance_to_apex == pytest.approx(radius, rel=1e-5)

    polar_image = np.zeros((256, 128), dtype=np.float32)
    polar_image[i, j] = 1.0
    expected = parameters.grid[i, j]

    converted, params = display.scan_convert_2d(
        polar_image, rlims=parameters.rlims, lateral_angle_limits=parameters.lateral_angle_limits
    )
    converted = ops.convert_to_numpy(converted)
    row, col = np.unravel_index(np.argmax(converted), converted.shape)

    x_left, x_right, z_bottom, z_top = parameters.extent_imshow
    x_found = x_left + (x_right - x_left) * col / (converted.shape[1] - 1)
    z_found = z_top + (z_bottom - z_top) * row / (converted.shape[0] - 1)

    # Within one output pixel of where the beamforming grid places that sample.
    resolution = ops.convert_to_numpy(params["resolution"])
    assert abs(x_found - expected[0]) < resolution
    assert abs(z_found - expected[2]) < resolution

    # Every backend must place the sample in the same output pixel.
    return np.array([x_found, z_found])


def test_scan_convert_reports_steps_under_the_limit_names():
    """The row and column steps are named after the limits they step through."""
    _, params_2d = display.compute_scan_convert_2d_coordinates(
        (64, 32), rlims=(0.01, 0.05), lateral_angle_limits=(-0.5, 0.5)
    )
    _, params_3d = display.compute_scan_convert_3d_coordinates(
        (16, 8, 8),
        rlims=(0.01, 0.05),
        lateral_angle_limits=(-0.5, 0.5),
        elevation_angle_limits=(-0.25, 0.25),
    )

    np.testing.assert_allclose(float(params_2d["dr"]), 0.04 / 63, rtol=1e-5)
    np.testing.assert_allclose(float(params_2d["d_lateral_angle"]), 1.0 / 31, rtol=1e-5)
    np.testing.assert_allclose(float(params_3d["d_lateral_angle"]), 1.0 / 7, rtol=1e-5)
    np.testing.assert_allclose(float(params_3d["d_elevation_angle"]), 0.5 / 7, rtol=1e-5)
    assert not {"d_rho", "d_theta", "d_phi"} & (params_2d.keys() | params_3d.keys())


def test_scan_convert_extent_matches_polar_parameters_extent():
    """The scan-converted image covers the polar grid's extent, not its xlims / zlims."""
    from zea import Parameters
    from zea.probes import create_curved_probe_geometry

    parameters = Parameters(
        probe_geometry=create_curved_probe_geometry(n_el=128, pitch=0.508e-3, radius=41e-3),
        grid_type="polar",
        lateral_angle_limits=(-0.6, 0.6),
        zlims=(0.0, 0.08),
        grid_size_z=64,
        grid_size_x=32,
        sampling_frequency=20e6,
        n_ax=2048,
    )
    _, params = display.scan_convert_2d(
        np.ones((64, 32), dtype=np.float32),
        parameters.rlims,
        parameters.lateral_angle_limits,
        distance_to_apex=parameters.distance_to_apex,
    )
    np.testing.assert_allclose(np.asarray(params["extent"]), parameters.extent, atol=1e-6)


def test_scan_convert_3d_distance_to_apex_only_relabels_z_extent():
    """Like 2D, ``distance_to_apex`` shifts z in the 3D extent and leaves the volume alone."""
    volume = np.random.default_rng(DEFAULT_TEST_SEED).random((16, 10, 10)).astype(np.float32)
    limits = {
        "rlims": (0.5, 1),
        "lateral_angle_limits": (-0.4, 0.4),
        "elevation_angle_limits": (-0.3, 0.3),
    }
    apex, params_apex = display.scan_convert_3d(volume, **limits)
    shifted, params_shifted = display.scan_convert_3d(volume, **limits, distance_to_apex=0.25)

    np.testing.assert_array_equal(np.asarray(shifted), np.asarray(apex))
    extent_apex = np.asarray(params_apex["extent"])
    extent_shifted = np.asarray(params_shifted["extent"])
    np.testing.assert_allclose(extent_shifted[4:], extent_apex[4:] - 0.25, atol=1e-6)
    np.testing.assert_array_equal(extent_shifted[:4], extent_apex[:4])


@backend_equality_check(decimal=5)
def test_scan_convert_op_jit_reports_extent_with_precomputed_coordinates():
    """Under JIT, ScanConvert with precomputed coordinates still reports the extent."""
    from keras import ops as kops

    from zea import display, ops

    image = np.random.default_rng(DEFAULT_TEST_SEED).random((1, 32, 16)).astype(np.float32)
    limits = {"rlims": (0.5, 1), "lateral_angle_limits": (-0.5, 0.5)}
    coordinates, expected = display.compute_scan_convert_2d_coordinates(image.shape[1:], **limits)

    op = ops.ScanConvert(with_batch_dim=True, jit_compile=True)
    out = op(data=image, coordinates=coordinates, **limits)

    extent = kops.convert_to_numpy(out["extent"])
    np.testing.assert_allclose(extent, kops.convert_to_numpy(expected["extent"]), atol=1e-6)
    return extent


def test_frustum_conversions_reject_mismatched_sizes():
    with pytest.raises(ValueError, match="should be the same"):
        display.frustum_to_xz(np.ones(3), np.ones(2))
    with pytest.raises(ValueError, match="should be the same"):
        display.frustum_to_xyz(np.ones(3), np.ones(3), np.ones(2))
