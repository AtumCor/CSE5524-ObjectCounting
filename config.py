# Configuration values for the detection and counting section
from dataclasses import dataclass

@dataclass
class DetectionConfig:
    min_area: int = 100
    max_area: int | None = None
    remove_small_holes_area: int = 64
    remove_border_objects: bool = False
    connectivity: int = 2
