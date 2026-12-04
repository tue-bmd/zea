"""Visualization functions for 2D and 3D ultrasound data."""

import importlib.resources
from typing import List, Optional, Tuple, Union, cast

import matplotlib.pyplot as plt
import numpy as np
from keras import ops
from keras.ops.image import crop_images
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as pltPath
from mpl_toolkits.axes_grid1 import ImageGrid
from mpl_toolkits.mplot3d.axes3d import Axes3D
from scipy.ndimage import zoom
from skimage import measure

from zea.display import frustum_to_xyz
from zea.internal.utils import deprecated_alias

DEFAULT_STYLE: str = str(importlib.resources.files("zea") / "zea_darkmode.mplstyle")


def set_mpl_style(style: str | None = None) -> None:
    """Set the matplotlib style.

    Args:
        style (str, optional): Path to the matplotlib style file.
        Defaults to "zea_darkmode.mplstyle", which is the default
        darkmode style used throughout the zea toolbox.

    """
    plt.style.use(style if style is not None else DEFAULT_STYLE)


def plot_image_grid(
    images: List[np.ndarray],
    ncols: Optional[int] = None,
    cmap: Optional[Union[str, List[str]]] = "gray",
    vmin: Optional[Union[float, List[float]]] = None,
    vmax: Optional[Union[float, List[float]]] = None,
    interpolation: Optional[str] = "auto",
    titles: Optional[List[str]] = None,
    suptitle: Optional[str] = None,
    aspect: Optional[Union[str, int, float, List[Union[str, int, float]]]] = None,
    figsize: Optional[Tuple[float, float]] = None,
    fig: Optional[plt.Figure] = None,
    fig_contents: Optional[List] = None,
    remove_axis: Optional[bool] = True,
    background_color: Optional[str] = None,
    text_color: Optional[str] = None,
    axes_pad: float = 0.1,
    **kwargs,
) -> Tuple[plt.Figure, List]:
    """Plot a batch of images in a grid.

    Args:
        images (List[np.ndarray]): batch of images.
        ncols (int, optional): Number of columns. Defaults to None.
        cmap (str or list, optional): Colormap. Defaults to 'gray'.
            If list, cmap must be of same length as images and is set for each axis.
        vmin (float or list, optional): Minimum plot value. Defaults to None.
            if list vmin must be of same length as images and is set for each axis.
        vmax (float or list , optional): Maximum plot value. Defaults to None.
             if list vmax must be of same length as images and is set for each axis.
        interpolation (str, optional): Interpolation method that mpl uses. Defaults to 'auto'.
        titles (list, optional): List of titles for subplots. Defaults to None.
        suptitle (str, optional): Title for the plot. Defaults to None.
        aspect (optional): Aspect ratio for imshow.
        figsize (tuple, optional): Figure size. Defaults to None.
        fig (figure, optional): Matplotlib figure object. Defaults to None. Can
            be used to plot on an existing figure.
        fig_contents (list, optional): List of matplotlib image objects. Defaults to None.
        remove_axis (bool, optional): Whether to remove axis. Defaults to True. If False, axes r
            emain but spines are colored to background and ticks/labels are hidden,
            allowing later label drawing to remain visible.
        background_color (str, optional): Background color. Defaults to None. (Matplotlib default)
        text_color (str, optional): Text color. Defaults to None. (Matplotlib default)
        axes_pad (float, optional): Padding between axes. Defaults to 0.1.
        **kwargs: arguments for plt.Figure.

    Returns:
        fig (figure): Matplotlib figure object
        fig_contents (list): List of matplotlib image objects.

    Example:
        .. doctest::

            >>> from zea.visualize import plot_image_grid
            >>> import numpy as np

            >>> images = [np.random.rand(128, 128) for _ in range(6)]

            >>> fig, fig_contents = plot_image_grid(
            ...     images,
            ...     ncols=3,
            ...     cmap="gray",
            ...     vmin=0,
            ...     vmax=1,
            ... )

    """
    # matplotlib can't read tensors on GPU
    images = [ops.convert_to_numpy(image) for image in images]

    if ncols is None:
        factors = [i for i in range(1, len(images) + 1) if len(images) % i == 0]
        ncols = factors[len(factors) // 2] if len(factors) else len(images) // 4 + 1
    nrows = int(len(images) / ncols) + int(len(images) % ncols)
    images_padded: list[np.ndarray | None] = [
        images[i] if len(images) > i else None for i in range(nrows * ncols)
    ]

    aspect_ratio = images[0].shape[1] / images[0].shape[0]
    if figsize is None:
        figsize = (ncols * 2, nrows * 2 / aspect_ratio)

    # get default colors for matplotlib
    if background_color is None:
        background_color = plt.rcParams["axes.facecolor"]
    if text_color is None:
        text_color = plt.rcParams["text.color"]

    # either supply both fig and fig_contents or neither
    assert (fig is None) == (fig_contents is None), "Supply both fig and fig_contents or neither"

    if fig is None:
        fig = plt.figure(figsize=figsize, **kwargs)
        axes = ImageGrid(fig, 111, nrows_ncols=(nrows, ncols), axes_pad=axes_pad)
        if background_color is not None:
            fig.patch.set_facecolor(background_color)
        fig.set_layout_engine("tight", pad=0.1)
    else:
        axes = fig.axes[: len(images_padded)]

    cmap_list: list[str | None]
    if isinstance(cmap, str):
        cmap_list = [cmap] * len(images_padded)
    elif cmap is None:
        cmap_list = [None] * len(images_padded)
    else:
        assert len(cmap) == len(images), (
            f"cmap must be a string or list of strings of length {len(images)}, but got {cmap}"
        )
        cmap_list = list(cmap)

    vmin_list: list[int | float | None]
    if isinstance(vmin, (int, float)):
        vmin_list = [vmin] * len(images_padded)
    elif vmin is None:
        vmin_list = [None] * len(images_padded)
    else:
        assert len(vmin) == len(images), (
            f"vmin must be a float or list of floats of length {len(images)}, but got {vmin}"
        )
        vmin_list = list(vmin)

    vmax_list: list[int | float | None]
    if isinstance(vmax, (int, float)):
        vmax_list = [vmax] * len(images_padded)
    elif vmax is None:
        vmax_list = [None] * len(images_padded)
    else:
        assert len(vmax) == len(images), (
            f"vmax must be a float or list of floats of length {len(images)}, but got {vmax}"
        )
        vmax_list = list(vmax)

    aspect_list: list[str | int | float | None]
    if isinstance(aspect, (int, float, str)):
        aspect_list = [aspect] * len(images_padded)
    elif aspect is None:
        aspect_list = [None] * len(images_padded)
    else:
        assert len(aspect) == len(images), (
            "aspect must be a float, int, str, or list of these "
            f"of length {len(images)}, but got {aspect}"
        )
        aspect_list = list(aspect)

    if fig_contents is None:
        fig_contents = [None for _ in range(len(images_padded))]
    for i, ax in enumerate(axes):  # ty: ignore[invalid-argument-type]
        image = images_padded[i]
        if image is None:
            ax.set_visible(False)
            continue
        if fig_contents[i] is None:
            im = ax.imshow(
                image,
                cmap=cmap_list[i],
                vmin=vmin_list[i],
                vmax=vmax_list[i],
                aspect=aspect_list[i],  # ty: ignore[invalid-argument-type]
                interpolation=interpolation,
            )
            fig_contents[i] = im
        else:
            fig_contents[i].set_data(image)
        if remove_axis:
            ax.axis("off")
        else:
            for spine in ax.spines.values():
                # spine.set_visible(False)
                spine.set_color(background_color)
            ax.tick_params(
                axis="both",
                which="both",
                bottom=False,
                top=False,
                left=False,
                right=False,
            )
            ax.set_xticklabels([])
            ax.set_yticklabels([])

        if titles:
            ax.set_title(titles[i], color=text_color)

    if suptitle:
        fig.suptitle(suptitle, color=text_color)

    fig.set_layout_engine("none")
    # use bbox_inches="tight" for proper tight layout when saving
    return fig, fig_contents


def plot_quadrants(ax, array, fixed_coord, cmap, slice_index, stride=1, centroid=None, **kwargs):
    """
    For a given 3D array, plot a plane with fixed_coord using four individual quadrants.

    Args:
        ax (matplotlib.axes.Axes3DSubplot): The 3D axis to plot on.
        array (numpy.ndarray): The 3D array to be plotted.
        fixed_coord (str): The coordinate to be fixed ('x', 'y', or 'z').
        cmap (str): The colormap to be used for plotting.
        slice_index (int or None): The index of the slice to be plotted.
            If None, the middle slice is used.
        stride (int, optional): The stride step for plotting. Defaults to 1.
        centroid (tuple, optional): centroid around which to break the quadrants.
            If None, the middle of the image is used.
        **kwargs: Additional keyword arguments for the plot_surface method.

    Returns:
        matplotlib.axes.Axes3DSubplot: The axis with the plotted quadrants.
    """
    nx, ny, nz = array.shape
    index = {
        "x": (
            slice_index if slice_index is not None else nx // 2,
            slice(None),
            slice(None),
        ),
        "y": (
            slice(None),
            slice_index if slice_index is not None else ny // 2,
            slice(None),
        ),
        "z": (
            slice(None),
            slice(None),
            slice_index if slice_index is not None else nz // 2,
        ),
    }[fixed_coord]
    plane_data = array[index]

    if centroid is None:
        centroid = [x // 2 for x in array.shape]
    coords = {"x": (1, 2), "y": (0, 2), "z": (0, 1)}
    n0, n1 = (centroid[i] for i in coords[fixed_coord])
    quadrants = [
        plane_data[:n0, :n1],
        plane_data[:n0, n1:],
        plane_data[n0:, :n1],
        plane_data[n0:, n1:],
    ]

    min_val = np.nanmin(array)
    max_val = np.nanmax(array)

    cmap = plt.get_cmap(cmap)

    for i, quadrant in enumerate(quadrants):
        facecolors = cmap((quadrant - min_val) / (max_val - min_val))
        if fixed_coord == "x":
            Y, Z = np.mgrid[: quadrant.shape[0] + 1, : quadrant.shape[1] + 1]
            X = (slice_index if slice_index is not None else nx // 2) * np.ones_like(Y)
            Y_offset = (i // 2) * n0
            Z_offset = (i % 2) * n1
            ax.plot_surface(
                X,
                Y + Y_offset,
                Z + Z_offset,
                rstride=stride,
                cstride=stride,
                facecolors=facecolors,
                shade=False,
                **kwargs,
            )
        elif fixed_coord == "y":
            X, Z = np.mgrid[: quadrant.shape[0] + 1, : quadrant.shape[1] + 1]
            Y = (slice_index if slice_index is not None else ny // 2) * np.ones_like(X)
            X_offset = (i // 2) * n0
            Z_offset = (i % 2) * n1
            ax.plot_surface(
                X + X_offset,
                Y,
                Z + Z_offset,
                rstride=stride,
                cstride=stride,
                facecolors=facecolors,
                shade=False,
                **kwargs,
            )
        elif fixed_coord == "z":
            X, Y = np.mgrid[: quadrant.shape[0] + 1, : quadrant.shape[1] + 1]
            Z = (slice_index if slice_index is not None else nz // 2) * np.ones_like(X)
            X_offset = (i // 2) * n0
            Y_offset = (i % 2) * n1
            ax.plot_surface(
                X + X_offset,
                Y + Y_offset,
                Z,
                rstride=stride,
                cstride=stride,
                facecolors=facecolors,
                shade=False,
                **kwargs,
            )
    return ax


def plot_biplanes(
    volume,
    cmap="gray",
    resolution=1.0,
    stride=1,
    slice_x=None,
    slice_y=None,
    slice_z=None,
    show_axes=None,
    fig=None,
    ax=None,
    **kwargs,
):
    """
    Plot three intersecting planes from a 3D volume in 3D space.

    Also known as ultrasound biplane visualization.

    Args:
        volume (ndarray): 3D numpy array representing the volume to be plotted.
        cmap (str, optional): Colormap to be used for plotting. Defaults to "gray".
        resolution (float, optional): Resolution factor for the volume. Defaults to 1.0.
        stride (int, optional): Stride for plotting the quadrants. Defaults to 1.
        slice_x (int, optional): Index for the slice in the x-plane. Defaults to None.
        slice_y (int, optional): Index for the slice in the y-plane. Defaults to None.
        slice_z (int, optional): Index for the slice in the z-plane. Defaults to None.
        show_axes (dict, optional): Dictionary to specify axis labels and extents.
            Defaults to None.
        fig (matplotlib.figure.Figure, optional): Matplotlib figure object.
            Defaults to None. Can be used to reuse the figure in a loop.
        ax (matplotlib.axes.Axes3DSubplot, optional): Matplotlib 3D axes object.
            Defaults to None. Can be used to reuse the axes in a loop.
        **kwargs: Additional keyword arguments for the plot_surface method.

    Returns:
        tuple: A tuple containing the figure and axes objects (fig, ax).

    Raises:
        AssertionError: If none of slice_x, slice_y, or slice_z are provided.
    """

    assert slice_x is not None or slice_y is not None or slice_z is not None, (
        "At least one slice index must be set."
    )

    volume = zoom(volume, (resolution, resolution, resolution), order=1)

    # Adjust slice indices if resolution < 1
    if resolution < 1:
        if slice_x is not None:
            slice_x = int(slice_x * resolution)
        if slice_y is not None:
            slice_y = int(slice_y * resolution)
        if slice_z is not None:
            slice_z = int(slice_z * resolution)

    # volume is grid_size_z, grid_size_x, n_y -> grid_size_x, n_y, grid_size_z
    volume = np.transpose(volume, (1, 2, 0))
    volume = np.flip(volume, axis=2)  # Flip the z-axis

    if fig is None:
        fig = plt.figure()
    if ax is None:
        ax3d: Axes3D = cast(Axes3D, fig.add_subplot(projection="3d"))
        ax3d.set_box_aspect(volume.shape)
        # Remove background and axes faces
        ax3d.grid(False)
        ax3d.xaxis.pane.fill = False  # ty: ignore[missing-attribute]
        ax3d.yaxis.pane.fill = False  # ty: ignore[missing-union-attribute]
        ax3d.zaxis.pane.fill = False
    else:
        ax3d = cast(Axes3D, ax)

    if slice_x is not None:
        plot_quadrants(ax3d, volume, "x", cmap=cmap, slice_index=slice_x, stride=stride, **kwargs)
    if slice_y is not None:
        plot_quadrants(ax3d, volume, "y", cmap=cmap, slice_index=slice_y, stride=stride, **kwargs)
    if slice_z is not None:
        plot_quadrants(ax3d, volume, "z", cmap=cmap, slice_index=slice_z, stride=stride, **kwargs)

    # Optionally show axes
    if show_axes:
        ax3d.set_xlabel(show_axes.get("x", ""))
        ax3d.set_ylabel(show_axes.get("y", ""))
        ax3d.set_zlabel(show_axes.get("z", ""))
        if "x_extent" in show_axes:
            ax3d.set_xticks(np.linspace(0, volume.shape[0], len(show_axes["x_extent"])))
            ax3d.set_xticklabels(show_axes["x_extent"])
        if "y_extent" in show_axes:
            ax3d.set_yticks(np.linspace(0, volume.shape[1], len(show_axes["y_extent"])))
            ax3d.set_yticklabels(show_axes["y_extent"])
        if "z_extent" in show_axes:
            ax3d.set_zticks(  # ty: ignore[not-callable]
                np.linspace(
                    0,
                    volume.shape[2],
                    len(show_axes["z_extent"]),
                )
            )
            ax3d.set_zticklabels(show_axes["z_extent"])  # ty: ignore[not-callable]
    else:
        ax3d.set_axis_off()

    return fig, ax3d


def plot_frustum_vertices(
    rlims=None,
    lateral_angle_limits=None,
    elevation_angle_limits=None,
    num_points=20,
    elevation_angle_plane=None,
    lateral_angle_plane=None,
    radius_plane=None,
    fig=None,
    ax=None,
    frustum_style=None,
    elevation_angle_style=None,
    lateral_angle_style=None,
    radius_style=None,
    *,
    rho_range=None,
    theta_range=None,
    phi_range=None,
    phi_plane=None,
    theta_plane=None,
    rho_plane=None,
    phi_style=None,
    theta_style=None,
    rho_style=None,
):
    """
    Plots the vertices of a frustum and highlights specified planes.

    The frustum is spanned by the radius, the lateral angle ``atan(x / z)`` and the
    elevation angle ``atan(y / z)``, as in :func:`zea.display.scan_convert_3d`.

    Args:
        rlims (tuple): Radius ``(r_min, r_max)``.
        lateral_angle_limits (tuple): Lateral angle ``atan(x / z)`` of the first and last sample
            [rad].
        elevation_angle_limits (tuple): Elevation angle ``atan(y / z)`` of the first and last
            sample [rad].
        num_points (int, optional): Number of points to generate along each edge.
            Defaults to 20.
        elevation_angle_plane (float or list, optional): Elevation angle(s) at which to plot
            plane(s). Defaults to None.
        lateral_angle_plane (float or list, optional): Lateral angle(s) at which to plot
            plane(s).
            Defaults to None.
        radius_plane (float or list, optional): Radius (radii) at which to plot plane(s).
            Defaults to None.
        fig (matplotlib.figure.Figure, optional): Figure object to plot on.
            Defaults to None. Can be used to reuse the figure in a loop.
        ax (matplotlib.axes.Axes3DSubplot, optional): Axes object to plot on.
            Defaults to None. Can be used to reuse the axes in a loop.
        frustum_style (dict, optional): Style dictionary for frustum edges. Can include
            'color', 'linestyle', 'linewidth', 'alpha', etc.
            Defaults to {'color': 'blue', 'linestyle': '-', 'linewidth': 2}.
        elevation_angle_style (dict, optional): Style dictionary for elevation angle plane(s). Can
            include 'color', 'linestyle', 'linewidth', 'alpha', etc.
            Defaults to {'color': 'yellow', 'linestyle': '-'}.
        lateral_angle_style (dict, optional): Style dictionary for lateral angle plane(s).
            Can include 'color', 'linestyle', 'linewidth', 'alpha', etc.
            Defaults to {'color': 'green', 'linestyle': '--'}.
        radius_style (dict, optional): Style dictionary for radius plane(s). Can include
            'color', 'linestyle', 'linewidth', 'alpha', etc.
            Defaults to {'color': 'red', 'linestyle': '--'}.
        rho_range (tuple, optional): Deprecated, use ``rlims``.
        theta_range (tuple, optional): Deprecated, use ``lateral_angle_limits``.
        phi_range (tuple, optional): Deprecated, use ``elevation_angle_limits``.
        phi_plane, theta_plane, rho_plane (optional): Deprecated, use
            ``elevation_angle_plane``, ``lateral_angle_plane`` and ``radius_plane``.
        phi_style, theta_style, rho_style (dict, optional): Deprecated, use
            ``elevation_angle_style``, ``lateral_angle_style`` and ``radius_style``.

    Returns:
        tuple: A tuple containing the figure and axes objects (fig, ax).

    Raises:
        ValueError: If no plane is specified (elevation_angle_plane, lateral_angle_plane, or
            radius_plane).

    Example:
        .. doctest::

            >>> from zea.visualize import plot_frustum_vertices
            >>> fig, ax = plot_frustum_vertices(
            ...     rlims=[0.1e-3, 10e-3],  # in m
            ...     lateral_angle_limits=[-0.6, 0.6],  # in rad
            ...     elevation_angle_limits=[-0.6, 0.6],  # in rad
            ...     elevation_angle_plane=0,
            ...     elevation_angle_style={"color": "red", "linestyle": "--", "linewidth": 2},
            ...     lateral_angle_plane=0.2,
            ...     lateral_angle_style={"color": "green", "linestyle": ":", "alpha": 0.7},
            ...     frustum_style={"color": "blue", "linewidth": 1.5},
            ... )
    """
    caller = "plot_frustum_vertices"
    rho_lims = deprecated_alias(rlims, rho_range, "rho_range", "rlims", caller)
    theta_lims = deprecated_alias(
        lateral_angle_limits, theta_range, "theta_range", "lateral_angle_limits", caller
    )
    phi_lims = deprecated_alias(
        elevation_angle_limits, phi_range, "phi_range", "elevation_angle_limits", caller
    )
    if rho_lims is None or theta_lims is None or phi_lims is None:
        raise ValueError("rlims, lateral_angle_limits and elevation_angle_limits are required.")
    # Below, theta, phi and rho stand for the polar angle, the elevation angle and the radius.
    phi_plane = deprecated_alias(
        elevation_angle_plane, phi_plane, "phi_plane", "elevation_angle_plane", caller
    )
    theta_plane = deprecated_alias(
        lateral_angle_plane, theta_plane, "theta_plane", "lateral_angle_plane", caller
    )
    rho_plane = deprecated_alias(radius_plane, rho_plane, "rho_plane", "radius_plane", caller)
    phi_style = deprecated_alias(
        elevation_angle_style, phi_style, "phi_style", "elevation_angle_style", caller
    )
    theta_style = deprecated_alias(
        lateral_angle_style, theta_style, "theta_style", "lateral_angle_style", caller
    )
    rho_style = deprecated_alias(radius_style, rho_style, "rho_style", "radius_style", caller)

    # Convert single values to lists
    phi_plane = [phi_plane] if isinstance(phi_plane, (int, float)) else phi_plane
    theta_plane = [theta_plane] if isinstance(theta_plane, (int, float)) else theta_plane
    rho_plane = [rho_plane] if isinstance(rho_plane, (int, float)) else rho_plane

    # Ensure at least one plane is specified
    if all(p is None for p in [phi_plane, theta_plane, rho_plane]):
        raise ValueError("At least one plane must be specified")

    # Build style dictionaries with defaults
    if frustum_style is None:
        frustum_style = {"color": "blue", "linestyle": "-", "linewidth": 2}

    if phi_style is None:
        phi_style = {"color": "yellow", "linestyle": "-"}

    if theta_style is None:
        theta_style = {"color": "green", "linestyle": "--"}

    if rho_style is None:
        rho_style = {"color": "red", "linestyle": "--"}

    # Define edges of the frustum
    edges = []

    # Edges along rho (vertical edges)
    for theta in theta_lims:
        for phi in phi_lims:
            edges.append(((rho_lims[0], theta, phi), (rho_lims[1], theta, phi)))

    # Edges along theta (near and far planes)
    for rho in rho_lims:
        for phi in phi_lims:
            edges.append(((rho, theta_lims[0], phi), (rho, theta_lims[1], phi)))

    # Edges along phi (near and far planes)
    for rho in rho_lims:
        for theta in theta_lims:
            edges.append(((rho, theta, phi_lims[0]), (rho, theta, phi_lims[1])))

    # Function to generate edge points
    def generate_edge_points(start, end, num_points):
        rho_points = np.linspace(start[0], end[0], num_points)
        theta_points = np.linspace(start[1], end[1], num_points)
        phi_points = np.linspace(start[2], end[2], num_points)
        return rho_points, theta_points, phi_points

    # Collect all points to determine axes limits
    all_points = []
    for edge in edges:
        rho_pts, theta_pts, phi_pts = generate_edge_points(edge[0], edge[1], num_points)
        x, y, z = frustum_to_xyz(rho_pts, theta_pts, phi_pts)
        all_points.extend(zip(x, y, -z))  # Flip z-axis

    all_points = np.array(all_points)
    x_min, x_max = np.min(all_points[:, 0]), np.max(all_points[:, 0])
    y_min, y_max = np.min(all_points[:, 1]), np.max(all_points[:, 1])
    z_min, z_max = np.min(all_points[:, 2]), np.max(all_points[:, 2])

    if fig is None:
        fig = plt.figure()
    if ax is None:
        ax3d: Axes3D = cast(Axes3D, fig.add_subplot(111, projection="3d"))
    else:
        ax3d = cast(Axes3D, ax)

    def _plot_edges(edges, **kwargs):
        for edge in edges:
            rho_pts, theta_pts, phi_pts = generate_edge_points(edge[0], edge[1], num_points)
            x, y, z = frustum_to_xyz(rho_pts, theta_pts, phi_pts)
            ax3d.plot(x, y, -z, **kwargs)

    # Plot frustum edges
    _plot_edges(edges, **frustum_style)

    def get_plane_edges(plane_value, plane_type):
        """Generate edges for a specific plane type (phi, theta, or rho)"""
        if plane_type == "phi":
            return [
                (
                    (rho_lims[0], theta_lims[0], plane_value),
                    (rho_lims[1], theta_lims[0], plane_value),
                ),
                (
                    (rho_lims[0], theta_lims[1], plane_value),
                    (rho_lims[1], theta_lims[1], plane_value),
                ),
                (
                    (rho_lims[0], theta_lims[0], plane_value),
                    (rho_lims[0], theta_lims[1], plane_value),
                ),
                (
                    (rho_lims[1], theta_lims[0], plane_value),
                    (rho_lims[1], theta_lims[1], plane_value),
                ),
            ]
        elif plane_type == "theta":
            return [
                (
                    (rho_lims[0], plane_value, phi_lims[0]),
                    (rho_lims[1], plane_value, phi_lims[0]),
                ),
                (
                    (rho_lims[0], plane_value, phi_lims[1]),
                    (rho_lims[1], plane_value, phi_lims[1]),
                ),
                (
                    (rho_lims[0], plane_value, phi_lims[0]),
                    (rho_lims[0], plane_value, phi_lims[1]),
                ),
                (
                    (rho_lims[1], plane_value, phi_lims[0]),
                    (rho_lims[1], plane_value, phi_lims[1]),
                ),
            ]
        else:  # rho
            return [
                (
                    (plane_value, theta_lims[0], phi_lims[0]),
                    (plane_value, theta_lims[1], phi_lims[0]),
                ),
                (
                    (plane_value, theta_lims[0], phi_lims[1]),
                    (plane_value, theta_lims[1], phi_lims[1]),
                ),
                (
                    (plane_value, theta_lims[0], phi_lims[0]),
                    (plane_value, theta_lims[0], phi_lims[1]),
                ),
                (
                    (plane_value, theta_lims[1], phi_lims[0]),
                    (plane_value, theta_lims[1], phi_lims[1]),
                ),
            ]

    # Plot plane edges
    plane_configs = [
        (phi_plane, "phi", phi_style),
        (theta_plane, "theta", theta_style),
        (rho_plane, "rho", rho_style),
    ]

    for planes, plane_type, style_dict in plane_configs:
        if planes is not None:
            for plane_value in planes:
                plane_edges = get_plane_edges(plane_value, plane_type)
                _plot_edges(plane_edges, **style_dict)

    # Set axes properties
    ax3d.set_xlim((x_min, x_max))
    ax3d.set_ylim((y_min, y_max))
    ax3d.set_zlim((z_min, z_max))
    ax3d.set_axis_off()
    ax3d.grid(False)
    ax3d.xaxis.pane.fill = False  # ty: ignore[missing-attribute]
    ax3d.yaxis.pane.fill = False  # ty: ignore[missing-union-attribute]
    ax3d.zaxis.pane.fill = False

    return fig, ax3d


def visualize_matrix(matrix, font_color="white", **kwargs):
    """
    Visualize a matrix with the values in each cell.
    """
    matrix = ops.convert_to_numpy(matrix)
    fig, ax = plt.subplots()
    cax = ax.imshow(matrix, **kwargs)
    fig.colorbar(cax)
    for (j, i), label in np.ndenumerate(matrix):
        ax.text(i, j, f"{label:.2f}", ha="center", va="center", color=font_color)
    return fig


def pad_or_crop_extent(image, extent, target_extent):
    """Pads and/or crops the extent of an image to match a target extent.

    This is useful for side by side comparison of images with different extents.

    Args:
        image (np.ndarray): The input image to be padded and/or cropped.
            Only 2D images are supported. Image shape must be (grid_size_z, grid_size_x).
        extent (tuple): The current extent of the image in the format
            (x_min, x_max, z_min, z_max).
        target_extent (tuple): The target extent to match in the format
            (x_min, x_max, z_min, z_max).

    Returns:
        np.ndarray: The padded and/or cropped image.
    """
    x_min, x_max, z_min, z_max = extent
    target_x_min, target_x_max, target_z_min, target_z_max = target_extent

    pixel_per_mm = np.array(image.shape) / np.array([z_max - z_min, x_max - x_min])

    pixels_to_add_left = int((x_min - target_x_min) * pixel_per_mm[1])
    pixels_to_add_right = int((target_x_max - x_max) * pixel_per_mm[1])
    pixels_to_add_top = int((z_min - target_z_min) * pixel_per_mm[0])
    pixels_to_add_bottom = int((target_z_max - z_max) * pixel_per_mm[0])

    # crop if negative, pad if positive
    pixels_to_crop_left = max(0, -pixels_to_add_left)
    pixels_to_crop_right = max(0, -pixels_to_add_right)
    pixels_to_crop_top = max(0, -pixels_to_add_top)
    pixels_to_crop_bottom = max(0, -pixels_to_add_bottom)
    pixels_to_pad_left = max(0, pixels_to_add_left)
    pixels_to_pad_right = max(0, pixels_to_add_right)
    pixels_to_pad_top = max(0, pixels_to_add_top)
    pixels_to_pad_bottom = max(0, pixels_to_add_bottom)

    # Crop the image
    image_cropped = crop_images(
        image[..., None],
        pixels_to_crop_top,
        pixels_to_crop_left,
        pixels_to_crop_bottom,
        pixels_to_crop_right,
        data_format="channels_last",
    )[..., 0]

    # Pad the image
    image_padded = np.pad(
        image_cropped,
        ((pixels_to_pad_top, pixels_to_pad_bottom), (pixels_to_pad_left, pixels_to_pad_right)),
        mode="constant",
        constant_values=0,
    )
    return image_padded


def plot_rectangle_from_mask(ax, mask, **kwargs):
    """Plots a rectangle box to axis from mask array.

    Is a simplified version of plot_shape_from_mask for rectangles.
    Useful for displaying bounding boxes on top of images.

    Args:
        ax (plt.ax): matplotlib axis
        mask (ndarray): numpy array with rectangle non-zero
            box defining the region of interest.
    Kwargs:
        edgecolor (str): color of the shape's edge
        facecolor (str): color of the shape's face
        linewidth (int): width of the shape's edge

    Returns:
        matplotlib.patches.Rectangle: the added rectangle patch, or None if mask is empty.
    """
    ys, xs = np.where(mask)
    if ys.size == 0 or xs.size == 0:
        return None
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    rect = Rectangle((x1, y1), x2 - x1 + 1, y2 - y1 + 1, **kwargs)
    return ax.add_patch(rect)


def plot_shape_from_mask(ax, mask, extent=None, **kwargs):
    """Plots a shape to axis from mask array.

    Is useful for displaying irregular shapes such as segmentations
    on top of images.

    Args:
        ax (plt.ax): matplotlib axis
        mask (ndarray): numpy array with non-zero
            shape defining the region of interest.
    Kwargs:
        edgecolor (str): color of the shape's edge
        facecolor (str): color of the shape's face
        linewidth (int): width of the shape's edge

    Returns:
        list[matplotlib.patches.PathPatch]: list of matplotlib patch objects
            added to the axis.

    Example:

        .. code-block:: python

            import matplotlib.pyplot as plt
            import numpy as np

            from zea.visualize import plot_shape_from_mask

            y, x = np.ogrid[-50:50, -50:50]
            mask = x**2 + y**2 <= 30**2
            fig, ax = plt.subplots()
            ax.imshow(np.random.rand(100, 100), cmap="gray")
            plot_shape_from_mask(ax, mask, edgecolor="red", alpha=0.5)
    """
    # Pad mask to ensure edge contours are found
    padded_mask = np.pad(mask, pad_width=1, mode="constant", constant_values=0)
    contours = measure.find_contours(padded_mask, 0.5)
    patches = []
    h, w = mask.shape
    for contour in contours:
        # Remove padding offset
        contour -= 1
        if extent is not None:
            # Map pixel (row, col) → data coordinates given extent=[left, right, bottom, top]
            x = extent[0] + contour[:, 1] * (extent[1] - extent[0]) / w
            y = extent[3] + contour[:, 0] * (extent[2] - extent[3]) / h
            coords = np.stack([x, y], axis=1)
        else:
            coords = contour[:, ::-1]
        path = pltPath(coords)
        patch = PathPatch(path, **kwargs)
        patches.append(ax.add_patch(patch))
    return patches
