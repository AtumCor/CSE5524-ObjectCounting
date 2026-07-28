# Data structures used by the detection and counting section
from dataclasses import dataclass
import numpy as np

@dataclass
class DetectionResult:
    cleaned_mask: np.ndarray
    labeled_image: np.ndarray
    regions: list

    @property
    def object_count(self):
        return len(self.regions)
