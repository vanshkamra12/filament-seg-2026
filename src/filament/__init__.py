"""Solar filament instance segmentation for the Solar Filament Segmentation Challenge 2026.

Pipeline: preprocess (limb-darkening removal) -> U-Net ensemble with TTA -> candidate
filaments -> PQ rescorer -> COCO RLE submission.
"""

__version__ = "1.0.0"
