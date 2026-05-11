from .nodes.OmniShotCut_Loader import OmniShotCutLoader
from .nodes.OmniShotCut_Detector import OmniShotCutDetector
from .nodes.OmniShotCut_ShortCount import OmniShotCutShortCount
from .nodes.OmniShotCut_VideoSplitter import OmniShotCutVideoSplitter

NODE_CLASS_MAPPINGS = {
    "OmniShotCutLoader": OmniShotCutLoader,
    "OmniShotCutDetector": OmniShotCutDetector,
    "OmniShotCutShortCount": OmniShotCutShortCount,
    "OmniShotCutVideoSplitter": OmniShotCutVideoSplitter,
}


NODE_DISPLAY_NAME_MAPPINGS = {
    "OmniShotCutLoader": "OmniShotCut Loader",
    "OmniShotCutDetector": "OmniShotCut Detector",
    "OmniShotCutShortCount": "OmniShotCut ShortCount",
    "OmniShotCutVideoSplitter": "OmniShotCut VideoSplitter",
}