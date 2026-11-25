"""Open reimplementation of SupertonicTTS (Supertone's Supertonic 2) in PyTorch."""
from supertonic_tts.__version__ import __version__
from supertonic_tts.utils.style import Style


def __getattr__(name: str):
    # Lazy: importing the package (e.g. when unpickling a module) stays light.
    if name == "SupertonicTTS":
        from supertonic_tts.pipeline import SupertonicTTS
        return SupertonicTTS
    raise AttributeError(name)


__all__ = ["SupertonicTTS", "Style", "__version__"]
