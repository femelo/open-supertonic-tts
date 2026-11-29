"""Locations used by the v2 research scripts. Set them with environment variables:

OST_ROOT    working directory holding tts_datasets/ (prepared corpora, TRAINING.md stage 0), runs/ and release/
OST_DATA    where the large generated sets go (golden_whole is under OST_ROOT/tts_datasets; golden_dense,
            golden_anchor and real_guided under OST_DATA); default OST_ROOT/tts_datasets
UTMOS_REPO  a clone of https://github.com/tarepan/SpeechMOS with utmos22_strong.pt (UTMOS22 weights) in it
OST_V1_DIR  the v1 release (default: downloaded from the Hub at revision "v1"); v2 was built from it
OST_V2_DIR  the v2 release, for evaluation (default: downloaded from the Hub, main)
"""
import os

ROOT = os.environ.get("OST_ROOT", os.path.expanduser("~/working"))
DATA = os.environ.get("OST_DATA", f"{ROOT}/tts_datasets")
UTMOS_REPO = os.environ.get("UTMOS_REPO", f"{ROOT}/SpeechMOS")


def _hub(rev):
    from huggingface_hub import snapshot_download
    return snapshot_download("fdemelo/open-supertonic2-pytorch", revision=rev)


V1 = os.environ.get("OST_V1_DIR") or _hub("v1")
V2 = os.environ.get("OST_V2_DIR") or _hub("main")
