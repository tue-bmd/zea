.. role:: geometry-probe
.. role:: geometry-transmit
.. role:: geometry-grid
.. role:: geometry-angle

.. _geometry:

Geometry and conventions
========================

This page shows the names zea uses for positions, distances and angles, in one common frame
of reference. All lengths are in metres and all angles in radians. The figures are not to
scale.

Colours mean the same in every figure:
:geometry-probe:`probe`, :geometry-transmit:`transmit`, :geometry-grid:`pixel grid` and
:geometry-angle:`angles`.

----------------------------
Probe
----------------------------

Every position in zea is given in the **transducer frame**, which is right-handed: ``x`` runs
along the array (lateral), ``y`` across it (elevation) and ``+z`` points into the medium
(axial, or depth). The origin is on the array, at its middle for the arrays that zea creates.

.. container:: geometry-figure

   .. raw:: html

      <div role="img" aria-label="Transducer frame with a flat array, and a curved array in the x-z plane">

   .. raw:: html
      :file: ../_static/geometry/probe.svg

   .. raw:: html

      </div>

   Left: a flat array, seen from behind. Right: a curved array in the x-z plane.

- ``probe_geometry`` holds the element centres ``(x, y, z)``, and
  :attr:`~zea.Parameters.aperture_size` is the distance between the outermost centres along
  each axis.
- ``pitch`` and ``kerf`` are derived by :class:`~zea.Probe` from ``probe_geometry`` and
  ``element_width``, for flat arrays with evenly spaced elements.
- For a curved array the middle of the array is at the origin and the other elements curve
  back toward ``-z``.
- Element normals (:func:`~zea.beamform.compute_element_normals`) are the axes of the receive
  cone set by ``f_number``. For a flat array they all equal ``+z``.

----------------------------
Transmit
----------------------------

A transmit has an origin, a direction and a focus distance along that direction:

.. math::

   \text{focal point} = \texttt{transmit\_origins} + \texttt{focus\_distances}
   \begin{pmatrix} \sin\theta\cos\phi \\ \sin\theta\sin\phi \\ \cos\theta \end{pmatrix}

.. container:: geometry-figure

   .. raw:: html

      <div role="img" aria-label="Origin, focus distance and steering angles of a transmit, and the three wave types">

   .. raw:: html
      :file: ../_static/geometry/transmit.svg

   .. raw:: html

      </div>

   Top: one transmit in the spherical angles that zea stores, and in the projected angles of the grid, where the beam is projected onto the x-z and y-z planes. Bottom: the sign of the focus distance sets the wave type. These are drawn in the x-z plane (``azimuth_angles = 0``), where :math:`\theta` equals the lateral angle.

Each of these variables has one entry per transmit. The stored angles and the grid angles are
the same for a transmit steered only along the array, and differ once it is also steered in
elevation, see :ref:`angle-conventions`.

.. _pixel-grid-geometry:

----------------------------
Pixel grid
----------------------------

.. container:: geometry-figure

   .. raw:: html

      <div role="img" aria-label="Cartesian and polar pixel grids in front of the same curved array">

   .. raw:: html
      :file: ../_static/geometry/grid.svg

   .. raw:: html

      </div>

   A cartesian and a polar grid in front of the same curved array.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * -
     - ``grid_type="cartesian"``
     - ``grid_type="polar"``
   * - :attr:`~zea.Parameters.zlims`
     - Depth of the first and last row
     - The same, along the central ray
   * - Lateral limits
     - :attr:`~zea.Parameters.xlims`
     - :attr:`~zea.Parameters.lateral_angle_limits`; ``xlims`` does not set the grid's width
   * - :attr:`~zea.Parameters.rlims`
     - Not used
     - ``zlims + distance_to_apex``, radii from the apex
   * - ``grid_size_z``, ``grid_size_x``
     - Pixels along ``z`` and ``x``
     - Pixels along each ray, and number of rays
   * - Pixel spacing
     - ``dz``, ``dx``
     - ``dr``, ``d_lateral_angle``
   * - :attr:`~zea.Parameters.extent`
     - ``xlims`` and ``zlims``
     - Bounding box of the sector, which is also the image after scan conversion

``extent`` is ordered ``(xmin, xmax, ymin, ymax, zmin, zmax)``. For a polar grid its top can
lie above ``zlims[0]``, because the corners of the inner arc are shallower than the central
ray. Use :attr:`~zea.Parameters.extent_imshow` to plot an image with matplotlib.

The rays of a polar grid fan out from its apex at ``(0, 0, -distance_to_apex)``. By default
:attr:`~zea.Parameters.distance_to_apex` follows from the shape of the probe: the radius of
curvature for a curved array, and 0 for a flat array. The transmits are not taken into
account, so set it yourself when the beams of a flat array meet in a virtual apex behind it.

Setting ``ylims`` and ``grid_size_y`` turns a cartesian grid into a 3D grid, with ``ylims`` as
the limits in elevation.

----------------------------
3D frustum
----------------------------

:func:`~zea.display.scan_convert_3d` converts a volume sampled in radius, lateral angle and
elevation angle, a frustum, to a cartesian volume. Beamforming on a polar grid is 2D only, so
these variables describe scan conversion and not a beamforming grid.

.. container:: geometry-figure

   .. raw:: html

      <div role="img" aria-label="3D frustum with its radius, lateral angle and elevation angle limits">

   .. raw:: html
      :file: ../_static/geometry/frustum.svg

   .. raw:: html

      </div>

   Left: the sampled volume and the bounding box of the converted volume. Right: the x-z and y-z planes through the apex, in which the angles are measured. Dashed lines there are hidden behind the x-z plane.

A sample at radius :math:`r` lies at that distance from the apex, also at the corners of the
volume, so the inner and outer surfaces are parts of a sphere. See
:func:`~zea.display.frustum_to_xyz` for the conversion.

.. _angle-conventions:

----------------------------
Angle and radius names
----------------------------

zea uses two separate angle systems, in radians, both in the transducer frame (``x``
along the array, ``y`` across it, ``+z`` into the medium). They are not the same
coordinates: a transmit's :math:`\theta` is not directly a grid angle. Convert between them with the formula
:ref:`below <angle-conversion>`.

**Transmit directions (spherical).** Each transmit's steering direction is stored in
`spherical coordinates <https://en.wikipedia.org/wiki/Spherical_coordinate_system>`_,
as in the file format.

.. list-table::
   :header-rows: 1
   :widths: 12 18 46 24

   * - Symbol
     - Name
     - Meaning
     - Variables
   * - :math:`\theta`
     - Polar angle (spherical)
     - Angle between a transmit direction and the ``+z`` axis. Signed, positive toward
       ``+x``.
     - ``polar_angles``, one per transmit
   * - :math:`\phi`
     - Azimuth angle (spherical)
     - Rotation of a transmit direction around the ``z`` axis, measured from ``+x``.
       Zero for 2D imaging. In 3D, kept in :math:`(-\pi/2, \pi/2]`, so the sign of
       :math:`\theta` still gives the side in ``x``.
     - ``azimuth_angles``, one per transmit

**Grid and scan conversion (projected).** Polar grids and scan conversion use a radius
plus angles projected onto the x-z and y-z planes, so a 3D volume is a frustum that
extends the 2D sector in elevation.

.. list-table::
   :header-rows: 1
   :widths: 12 18 46 24

   * - Symbol
     - Name
     - Meaning
     - Variables
   * - :math:`r`, :math:`\rho`
     - Radius
     - Distance from the apex of the polar grid [m]. Not the depth: depth is measured
       from the array, so ``rlims = zlims + distance_to_apex``.
     - ``rlims``, first and last row of a polar grid; ``radius`` in the frustum functions
       (:func:`zea.display.frustum_to_xyz` etc.); ``n_r`` rows; ``dr`` row spacing from
       :class:`zea.ops.ScanConvert`
   * - :math:`\operatorname{atan}(x/z)`
     - Lateral angle
     - Angle from ``+z`` within the x-z plane, signed, positive toward ``+x``. In 3D, the
       angle of the direction's projection onto that plane.
     - ``lateral_angle_limits``, first and last column of a polar grid; ``lateral_angle``
       in the frustum functions; ``n_lateral_angles`` columns; ``d_lateral_angle`` column
       spacing
   * - :math:`\operatorname{atan}(y/z)`
     - Elevation angle
     - Angle from ``+z`` within the y-z plane, signed, positive toward ``+y``. Only in 3D.
     - ``elevation_angle_limits``, first and last slice of a 3D frustum;
       ``elevation_angle`` in the frustum functions; ``n_elevation_angles`` slices;
       ``d_elevation_angle`` slice spacing

.. _angle-conversion:

**From transmit to grid.** To find where a transmit falls on the grid, convert its
spherical angles:

.. math::

   \operatorname{atan}(x/z) = \operatorname{atan}(\tan\theta\cos\phi), \qquad
   \operatorname{atan}(y/z) = \operatorname{atan}(\tan\theta\sin\phi)

A transmit steered only along the array has a lateral angle equal to :math:`\theta`.
Once it is also steered in elevation, the two differ.

.. note::

   **Physics vs. mathematics convention.** zea uses the physics convention (ISO 80000-2):
   :math:`\theta` is the polar angle from ``+z`` and :math:`\phi` the azimuth around
   ``z``.

.. note::

   **Ultrasound jargon.** In ultrasound, "azimuth" usually names the *lateral* direction,
   along the array (``x``). We instead follow the
   `spherical coordinate system <https://en.wikipedia.org/wiki/Spherical_coordinate_system>`_ where
   azimuth :math:`\phi` is the rotation around the ``z`` axis.

   "Elevation" keeps its ultrasound meaning: the tilt toward ``y``, across the array,
   :math:`\operatorname{atan}(y/z)`. The spherical coordinate system uses the same word for
   the complement of the polar angle, :math:`\pi/2 - \theta`, measured from the x-y plane;
   zea does not use that angle.
