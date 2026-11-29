"""Fresh reference latents for the 54-speaker eval set, per package speech encoder (as encode_voice_style does)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); from _paths import ROOT, DATA, UTMOS_REPO, V1, V2  # noqa: E402,F401
import json, os, sys, random, torch
from open_supertonic_tts.audio.degrade import degrade
DEG = os.environ.get("DEG") == "1"
from open_supertonic_tts.models.modules.speech_autoencoding.speech_autoencoder import SpeechPreprocessor
from open_supertonic_tts.models.speech_generator import SpeechGenerator
D = os.path.dirname(os.path.abspath(__file__)); dev = "cuda"
M = f"{ROOT}/tts_datasets/style_eval/eval_manifest.jsonl"
for tag, pkg in [("v1", f"{V1}/pt"), ("v2", f"{V2}/pt")]:
    enc = torch.load(f"{pkg}/speech-encoder.pt", weights_only=False, map_location=dev).eval()
    g = SpeechGenerator(); g.load_from_pt(pkg); comp = g.lat_compressor.to(dev).eval(); pre = SpeechPreprocessor(sample_rate=44100).to(dev)
    tag = tag + ("_deg" if DEG else ""); os.makedirs(f"{D}/{tag}", exist_ok=True); out = open(f"{D}/manifest_{tag}.jsonl", "w")
    for l in open(M):
        it = json.loads(l); x = torch.load(it["ref"]["audio_path"], map_location="cpu"); x = (x if torch.is_tensor(x) else x["audio"]).float().reshape(1, -1).to(dev)
        if DEG: xd, desc = degrade(x.cpu().reshape(-1), random.Random(it["id"])); x = xd.reshape(1, -1).to(dev); it["ref"]["degraded"] = desc
        x = (x * (0.1 / x.pow(2).mean().sqrt().clamp_min(1e-8))).clamp(-1, 1)
        with torch.no_grad(): z, _ = comp(enc(pre(x)))
        p = f"{D}/{tag}/{it['id']}.lat.pt"; torch.save(z[0].cpu(), p); it["ref"]["latent_path"] = p; out.write(json.dumps(it) + "\n")
    out.close(); print(tag, "done", flush=True)
