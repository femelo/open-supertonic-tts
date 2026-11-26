"""Per-voice refinement of a cloned style.

The style encoders give a voice style in one forward pass, but on many voices
it lands only near the speaker.  :class:`VoiceRefiner` starts from that style
and optimizes the TTL style tokens for one reference recording: it
synthesizes a few sentences differentiably through the frozen text encoder,
vector field and vocoder, and pulls the result towards the reference with
losses that need no transcript of the reference:

* x-vector cosine (``microsoft/unispeech-sat-base-plus-sv``; evaluation
  uses a different model, WavLM-SV, so the gains are not just fitted to
  the metric);
* WavLM-base-plus statistics pooled over voiced frames: the mean of layer 3
  (timbre) and the standard deviation of layer 6 (texture);
* the normalized autocorrelation over the pitch lag range (60–500 Hz).

Regularizers keep the style usable: tokens stay on the unit sphere (like
the presets) and near the preset voices' manifold, and a small pull keeps
them close to the encoder's starting point.  The duration (DP) style is
left as the encoder computed it.

A content term keeps the words intelligible: each step also synthesizes the
same sentence, noise and length with the starting style, and the upper WavLM
layers (phonetic content) of the two are kept close frame by frame.  Every
25 steps a held-out sentence checks the current style: checkpoints whose
content drifts too far are rejected, and the best-scoring remaining one (or
the starting style) is returned.

On 20 VCTK training speakers, refinement raised speaker similarity (WavLM-SV)
from 0.742 to 0.844, against 0.761 for the best preset voice per speaker, with
2.1 % WER.  Runs vary: the same voice can end 0.1 apart, so try another
``seed`` if a result disappoints.

A GPU is recommended: the default 150 steps take about 45 s, checks included.
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F
import torchaudio

from open_supertonic_tts.utils.style import Style

SAMPLE_RATE = 44100
SV_SR = 16000

# Sentences synthesized during refinement, cycled over the steps.
REFINE_TEXTS = {
    "en": [
        "The old lighthouse keeper climbed the stairs every evening to watch the ships come home.",
        "Could you please send me the report before the meeting starts tomorrow morning?",
        "We walked along the river until the lights of the city appeared behind the hills.",
    ],
    "es": [
        "El viejo farero subía las escaleras cada tarde para ver regresar los barcos.",
        "¿Podrías enviarme el informe antes de que empiece la reunión mañana por la mañana?",
        "Caminamos junto al río hasta que aparecieron las luces de la ciudad detrás de las colinas.",
    ],
    "fr": [
        "Le vieux gardien du phare montait l'escalier chaque soir pour regarder rentrer les bateaux.",
        "Pourriez-vous m'envoyer le rapport avant le début de la réunion demain matin ?",
        "Nous avons longé la rivière jusqu'à ce que les lumières de la ville apparaissent derrière les collines.",
    ],
    "pt": [
        "O velho faroleiro subia as escadas todas as noites para ver os navios voltarem.",
        "Você poderia me enviar o relatório antes de a reunião começar amanhã de manhã?",
        "Caminhamos ao longo do rio até que as luzes da cidade apareceram atrás das colinas.",
    ],
    "ko": [
        "늙은 등대지기는 매일 저녁 계단을 올라 배들이 돌아오는 것을 지켜보았다.",
        "내일 아침 회의가 시작되기 전에 보고서를 보내 주시겠어요?",
        "우리는 언덕 너머로 도시의 불빛이 보일 때까지 강을 따라 걸었다.",
    ],
}


# Held-out sentence for the drift check (never used as a refinement sentence).
CHECK_TEXTS = {
    "en": "The quick brown fox jumps over the lazy dog near the quiet river bank.",
    "es": "El rápido zorro marrón salta sobre el perro perezoso junto a la orilla tranquila del río.",
    "fr": "Le renard brun et rapide saute par-dessus le chien paresseux près de la rive calme.",
    "pt": "A rápida raposa marrom salta sobre o cão preguiçoso perto da margem tranquila do rio.",
    "ko": "재빠른 갈색 여우가 조용한 강둑 근처에서 게으른 개를 뛰어넘는다.",
}


def _autocorr(x: torch.Tensor, lag_min: int, lag_max: int) -> torch.Tensor:
    """Energy-normalized autocorrelation of (B, T) audio over [lag_min, lag_max)."""
    n = x.size(-1)
    n_fft = 2 ** math.ceil(math.log2(2 * n - 1))
    ac = torch.fft.irfft(torch.fft.rfft(x.float(), n=n_fft).abs() ** 2, n=n_fft)[..., :n]
    return (ac / (ac[..., :1] + 1e-7))[..., lag_min:lag_max]


class VoiceRefiner:
    """Optimizes a cloned voice style against its reference recording.

    Built lazily by :meth:`OpenSupertonicTTS.clone_voice` (``refine_steps > 0``);
    it can also be used directly to refine any :class:`Style`.
    """

    def __init__(
        self,
        tts,
        sv_model: str = "microsoft/unispeech-sat-base-plus-sv",
        wavlm_model: str = "microsoft/wavlm-base-plus",
    ) -> None:
        from transformers import AutoModel, UniSpeechSatForXVector

        self.tts = tts
        dev = tts.device
        self.sv = UniSpeechSatForXVector.from_pretrained(sv_model).to(dev).eval().requires_grad_(False)
        self.wavlm = AutoModel.from_pretrained(wavlm_model).to(dev).eval().requires_grad_(False)
        self.anchor = self._preset_anchor()
        self.content_layers = (9, 10, 11, 12)   # WavLM layers that carry phonetic content

    # ------------------------------------------------------------------ helpers
    def _preset_anchor(self) -> torch.Tensor | None:
        """Per-token mean direction of the preset voices' TTL styles (50, 256)."""
        if not self.tts.voices:
            return None
        st = torch.stack([F.normalize(self.tts.load_voice(v).ttl_enc[0].float(), dim=-1) for v in self.tts.voices])
        return F.normalize(st.mean(0), dim=-1).to(self.tts.device)

    def _features(self, wav16: torch.Tensor) -> dict[str, torch.Tensor]:
        """Speaker features of (1, T) 16 kHz audio: x-vector, pooled WavLM stats, autocorrelation."""
        x = wav16 - wav16.mean(-1, keepdim=True)
        x = x / (x.std(-1, keepdim=True) + 1e-7)            # the models' own input normalization
        out = self.wavlm(input_values=x, output_hidden_states=True)
        h3, h6 = out.hidden_states[3][0].float(), out.hidden_states[6][0].float()
        e = h3.norm(dim=-1)
        vad = e > 0.01 * e.max()
        h3, h6 = (h3[vad], h6[vad]) if vad.sum() > 4 else (h3, h6)
        return {
            "content": torch.stack([out.hidden_states[i][0].float() for i in self.content_layers]).mean(0),
            "xvec": F.normalize(self.sv(input_values=x).embeddings.float(), dim=-1)[0],
            "timbre": h3.mean(0),
            "texture": h6.std(0),
            "pitch": _autocorr(wav16, SV_SR // 500, SV_SR // 60)[0],
        }

    def _synthesize(self, stl: torch.Tensor, dur_style: torch.Tensor, text: str, lang: str,
                    n_ode_steps: int, gen: torch.Generator, noise_seed: int) -> torch.Tensor:
        """Differentiable synthesis with TTL style ``stl``; returns (1, T) audio at 16 kHz."""
        tts, g = self.tts, self.tts.generator
        dev = tts.device
        txt_ids, txt_msk = tts.vectorizer.tokenize([text], lang_seq=lang)
        txt_ids, txt_msk = txt_ids.to(dev), txt_msk.to(dev)
        with torch.no_grad():
            duration = g.dur_predictor.predict(txt_ids, stl_emb=dur_style, txt_msk=txt_msk)
            lat_msk = g.get_latent_mask(duration)
        w = g.lat_encoder
        txt_emb = w.text_encoder(txt_ids, stl_emb=stl, txt_msk=txt_msk)
        z = torch.randn(1, w.latent_dim, lat_msk.size(-1),
                        generator=torch.Generator().manual_seed(noise_seed)).to(dev)
        dt = torch.tensor([1.0 / n_ode_steps], device=dev)
        for i in range(n_ode_steps):
            t = torch.tensor([i / n_ode_steps], device=dev)
            z = w.vector_field.solve(z, txt_emb, stl, lat_msk, txt_msk, t, dt)
        audio = tts.vocoder(z * lat_msk).reshape(1, -1)
        return torchaudio.functional.resample(audio, SAMPLE_RATE, SV_SR)

    # -------------------------------------------------------------------- main
    def refine(
        self,
        style: Style,
        reference: torch.Tensor,
        sample_rate: int,
        steps: int = 150,
        lr: float = 2e-3,
        lang: str = "en",
        texts: list[str] | None = None,
        n_ode_steps: int = 10,
        lambda_sv: float = 1.0,
        lambda_timbre: float = 1.0,
        lambda_texture: float = 0.5,
        lambda_pitch: float = 1.0,
        lambda_manifold: float = 10.0,
        manifold_tau: float = 0.88,
        lambda_anchor: float = 0.5,
        lambda_content: float = 2.0,
        seed: int = 0,
        verbose: bool = False,
        max_drift: float = 0.45,
        checkpoint_every: int = 25,
        on_checkpoint=None,
    ) -> Style:
        """Return a new :class:`Style` whose TTL tokens are fitted to ``reference``.

        ``reference`` is a mono waveform ``(T,)`` at ``sample_rate``.

        Every ``checkpoint_every`` steps the current style is checked on a
        held-out sentence: its content drift (1 − cosine of the upper WavLM
        layers against the starting style, same noise and length) must stay
        below ``max_drift`` (above about 0.5, words start to get garbled), and
        its speaker score against the reference (x-vector and WavLM timbre) is
        computed.  The passing checkpoint with the best score is returned; the
        starting style competes too, so the result is never worse than it by
        that score.  ``max_drift=None`` returns the final step.
        """
        dev = self.tts.device
        texts = texts or REFINE_TEXTS.get(lang, REFINE_TEXTS["en"])
        ref16 = torchaudio.functional.resample(reference.float().reshape(1, -1), sample_rate, SV_SR).to(dev)
        with torch.no_grad():
            tgt = self._features(ref16)
        init = F.normalize(style.ttl_enc.to(dev).float(), dim=-1)
        dur_style = style.dur_prd.to(dev).float()
        param = torch.nn.Parameter(init.clone())
        opt = torch.optim.Adam([param], lr=lr)
        gen = torch.Generator().manual_seed(seed)
        rnd = random.Random(seed)
        for m in (self.tts.generator, self.tts.vocoder):
            m.requires_grad_(False)
        check_text = CHECK_TEXTS.get(lang, CHECK_TEXTS["en"])
        best, best_score = style, (None if max_drift is None else
                                   self._check(init, init, dur_style, check_text, lang, n_ode_steps, tgt)[1])

        for step in range(steps):
            stl = F.normalize(param, dim=-1)
            text, noise_seed = rnd.choice(texts), rnd.randrange(2**31)
            with torch.no_grad():   # the same sentence, noise and length with the starting style
                content0 = self._features(
                    self._synthesize(init, dur_style, text, lang, n_ode_steps, gen, noise_seed))["content"]
            wav16 = self._synthesize(stl, dur_style, text, lang, n_ode_steps, gen, noise_seed)
            f = self._features(wav16)
            T = min(f["content"].size(0), content0.size(0))
            loss_content = (1 - F.cosine_similarity(f["content"][:T], content0[:T], dim=-1)).mean()
            loss_sv = 1 - (f["xvec"] * tgt["xvec"]).sum()
            loss_timbre = 1 - F.cosine_similarity(f["timbre"], tgt["timbre"], dim=0)
            loss_texture = 1 - F.cosine_similarity(f["texture"], tgt["texture"], dim=0)
            loss_pitch = (f["pitch"] - tgt["pitch"]).abs().mean()
            loss = (lambda_sv * loss_sv + lambda_timbre * loss_timbre + lambda_texture * loss_texture
                    + lambda_pitch * loss_pitch + lambda_content * loss_content)
            if self.anchor is not None:
                loss = loss + lambda_manifold * F.relu(manifold_tau - (stl * self.anchor).sum(-1)).mean()
            loss = loss + lambda_anchor * (1 - (stl * init).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (step + 1) % checkpoint_every == 0 or step + 1 == steps:
                ttl_ck = F.normalize(param.detach(), dim=-1)
                current = Style(ttl_enc=ttl_ck.to(style.ttl_enc.dtype).cpu(), dur_prd=style.dur_prd.clone())
                if max_drift is None:
                    best = current
                else:
                    drift, score = self._check(init, ttl_ck, dur_style, check_text, lang, n_ode_steps, tgt)
                    keep = drift < max_drift and score > best_score
                    if keep:
                        best, best_score = current, score
                    if verbose:
                        print(f"refine {step + 1:4d}: drift {drift:.3f} speaker {score:.3f} "
                              f"({'kept' if keep else 'rejected'})")
                if on_checkpoint is not None:
                    on_checkpoint(step + 1, current)
            if verbose and (step % 25 == 0 or step == steps - 1):
                print(f"refine {step:4d}: sv {loss_sv.item():.3f} timbre {loss_timbre.item():.3f} "
                      f"texture {loss_texture.item():.3f} pitch {loss_pitch.item():.4f} content {loss_content.item():.3f}")

        return best

    @torch.no_grad()
    def _check(self, init: torch.Tensor, stl: torch.Tensor, dur_style: torch.Tensor, text: str,
               lang: str, n_ode_steps: int, tgt: dict, seeds: tuple[int, ...] = (11, 12)) -> tuple[float, float]:
        """(content drift from ``init``, speaker score against the reference) of style ``stl``
        on a held-out sentence, averaged over noise seeds.  The speaker score is the mean of the
        x-vector and WavLM-timbre cosines to the reference."""
        drift, score = [], []
        for seed in seeds:
            fa = self._features(self._synthesize(stl, dur_style, text, lang, n_ode_steps, None, seed))
            fb = self._features(self._synthesize(init, dur_style, text, lang, n_ode_steps, None, seed))
            T = min(fa["content"].size(0), fb["content"].size(0))
            drift.append(float((1 - F.cosine_similarity(fa["content"][:T], fb["content"][:T], dim=-1)).mean()))
            score.append(0.5 * float((fa["xvec"] * tgt["xvec"]).sum())
                         + 0.5 * float(F.cosine_similarity(fa["timbre"], tgt["timbre"], dim=0)))
        return sum(drift) / len(drift), sum(score) / len(score)
