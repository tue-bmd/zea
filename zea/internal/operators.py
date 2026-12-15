"""Deprecated: moved to :mod:`zea.models.measurement`."""

from zea import log
from zea.models.measurement import (
    FourierBlurMeasurement as FourierBlurOperator,
)
from zea.models.measurement import (
    IdentityMeasurement as IdentityOperator,
)
from zea.models.measurement import (
    InpaintingMeasurement as InpaintingOperator,
)
from zea.models.measurement import (
    LinearInterpMeasurement as LinearInterpOperator,
)
from zea.models.measurement import (
    MeasurementModel as Operator,
)

log.deprecated(
    "zea.internal.operators is deprecated; use zea.models.measurement "
    "(Operator is now MeasurementModel, e.g. InpaintingOperator is InpaintingMeasurement)."
)

__all__ = [
    "FourierBlurOperator",
    "IdentityOperator",
    "InpaintingOperator",
    "LinearInterpOperator",
    "Operator",
]
