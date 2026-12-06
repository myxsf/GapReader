"""GapReader and GapCheck: locating information gaps and dividing human-AI work in understanding scalar field
visualizations without their underlying data."""

from . import datarequest, gapcheck, image, query, threshold
from .datarequest import FieldProvider, pull, push, settle
from .framework import GapReader, Result
from .gapcheck import decide, evidence, verdict, verify, witnesses
from .threshold import flag_reason, flag_threshold

__version__ = "1.0.0"
