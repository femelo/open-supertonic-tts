"""Open reimplementation of SupertonicTTS (Supertone's Supertonic 2) in PyTorch."""
from open_supertonic_tts import _compat
from open_supertonic_tts.__version__ import __version__
from open_supertonic_tts.utils.style import Style

_compat.install()  # modules pickled as ``supertonic_tts.*`` keep loading


def __getattr__(name: str):
    # Lazy: importing the package (e.g. when unpickling a module) stays light.
    if name == "OpenSupertonicTTS":
        from open_supertonic_tts.pipeline import OpenSupertonicTTS
        return OpenSupertonicTTS
    raise AttributeError(name)


__all__ = ["OpenSupertonicTTS", "Style", "__version__"]
