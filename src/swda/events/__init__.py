"""Automatic detection of solar-wind structures in cleaned OMNI data.

    swda.events.cir     corotating interaction regions (CIRs), v0
    swda.events.io      read cleaned 1-min files for any time range

Sheath and magnetic-cloud detectors will follow in the same style: every
threshold lives in a settings dataclass, every event keeps a pass/fail column
for each criterion, so a detected list can be compared criterion by criterion
with a hand-made catalogue.
"""

from swda.events.cir import CIRSettings, detect_cirs, hourly

__all__ = ["CIRSettings", "detect_cirs", "hourly"]
