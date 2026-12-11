"""Beamforming subpackage for ultrasound imaging.

The ``zea.beamform`` subpackage provides core algorithms and utilities for ultrasound beamforming,
including delay calculations, time-of-flight correction, lens correction, and pressure field computation.

Everything is importable from ``zea.beamform`` directly, e.g.
``from zea.beamform import tof_correction``. The functions are documented under that
name, on the page of the module they belong to:

- :mod:`zea.beamform.admire`: Aperture Domain Model Image REconstruction (ADMIRE).
- :mod:`zea.beamform.beamformer`: time-of-flight correction and delay computation.
- :mod:`zea.beamform.delays`: transmit delays for plane wave and focused transmits.
- :mod:`zea.beamform.geometry`: transmit type checks and element normals.
- :mod:`zea.beamform.lens_correction`: lens-corrected travel times.
- :mod:`zea.beamform.pfield`: pressure field for transmit compounding.
- :mod:`zea.beamform.phantoms`: point-scatterer phantoms for simulation.
- :mod:`zea.beamform.pixelgrid`: pixel grids for beamforming and scan conversion.

For practical usage and examples of integrating beamforming operations into a processing pipeline,
see the pipeline example notebook: :doc:`../notebooks/pipeline/zea_pipeline_example`

"""

from . import admire, beamformer, delays, geometry, lens_correction, pfield, phantoms, pixelgrid
from .admire import ADMIREConfig, ADMIREModels, apply_admire, generate_admire_models
from .beamformer import (
    apply_delays,
    calculate_delays,
    calculate_delays_heterogeneous_medium,
    complex_rotate,
    compute_receive_distances,
    fnum_window_fn_hann,
    fnum_window_fn_rect,
    fnum_window_fn_tukey,
    fnumber_mask,
    tof_correction,
    transmit_delays,
)
from .delays import compute_t0_delays_focused, compute_t0_delays_planewave, plot_t0_delays
from .geometry import compute_element_normals, is_diverging, is_focused, is_plane_wave
from .lens_correction import compute_lens_corrected_travel_times
from .pfield import compute_pfield
from .pixelgrid import (
    aliasing_limits,
    cartesian_pixel_grid,
    check_for_aliasing,
    polar_pixel_grid,
    radial_pixel_grid,
    scanline_aligned_apodization,
    scanline_pixel_grid,
    transmit_direction_bounds,
)

__all__ = [
    # submodules
    "admire",
    "beamformer",
    "delays",
    "geometry",
    "lens_correction",
    "pfield",
    "phantoms",
    "pixelgrid",
    # admire
    "ADMIREConfig",
    "ADMIREModels",
    "apply_admire",
    "generate_admire_models",
    # beamformer
    "apply_delays",
    "calculate_delays",
    "calculate_delays_heterogeneous_medium",
    "complex_rotate",
    "compute_receive_distances",
    "fnum_window_fn_hann",
    "fnum_window_fn_rect",
    "fnum_window_fn_tukey",
    "fnumber_mask",
    "tof_correction",
    "transmit_delays",
    # delays
    "compute_t0_delays_focused",
    "compute_t0_delays_planewave",
    "plot_t0_delays",
    # geometry
    "compute_element_normals",
    "is_diverging",
    "is_focused",
    "is_plane_wave",
    # lens_correction
    "compute_lens_corrected_travel_times",
    # pfield
    "compute_pfield",
    # pixelgrid
    "aliasing_limits",
    "cartesian_pixel_grid",
    "check_for_aliasing",
    "polar_pixel_grid",
    "radial_pixel_grid",
    "scanline_aligned_apodization",
    "scanline_pixel_grid",
    "transmit_direction_bounds",
]
