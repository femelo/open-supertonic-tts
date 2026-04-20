"""Generate the Golden Dataset for latent-space distillation training.

For each (language, text prompt, jittered style) triplet, runs the full ONNX
inference pipeline to produce a (audio, mel-spectrogram, latent) triple and
writes it to disk. The latent is the compressed AE latent (144, T_lat) that the
vocoder uses as input — exactly what the encoder should learn to reproduce.

Usage
-----
python -m supertonic_tts.generate_golden_dataset \
    --onnx-dir assets/onnx \
    --styles-dir assets/voice_styles \
    --output-dir /data/golden_dataset \
    --pairs-per-lang 300 \
    --n-steps 10
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
import torchaudio

logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
_LOGGER = logging.getLogger("supertonic_tts.generate_golden")

# ---------------------------------------------------------------------------
# Multilingual text prompts — 60 sentences per language, covering:
#   - Declaratives (varied topics, lengths)
#   - Questions (rising intonation)
#   - Exclamations (high pitch, stress peaks)
#   - Short utterances (< 6 words)
#   - Numbers written in text form (different rhythmic patterns)
#   - Language-specific phoneme targets (see per-language comments)
# ---------------------------------------------------------------------------
PROMPTS: dict[str, list[str]] = {
    "en": [
        # --- declaratives ---
        "The sun sets slowly over the distant mountains.",
        "She laughed at the unexpected joke.",
        "Technology changes everything, but people remain the same.",
        "He walked through the forest, listening to the birds.",
        "The coffee was hot and the morning was cold.",
        "Children played happily in the park all afternoon.",
        "Music has the power to heal the deepest wounds.",
        "The scientist discovered something remarkable in the laboratory.",
        "Stars twinkle brightly on a clear winter night.",
        "She whispered softly into the phone.",
        "The old library held thousands of forgotten stories.",
        "Rain tapped gently against the window pane.",
        "History teaches us lessons we often forget.",
        "A gentle breeze rustled the autumn leaves.",
        "The doctor spoke with calm authority and compassion.",
        "Mountains challenge us to reach for something greater.",
        "She finished the novel in a single weekend.",
        "The festival brought the entire community together.",
        "Silence can sometimes say more than words.",
        "He prepared a delicious meal for his family.",
        "The river flows quietly through the ancient valley.",
        "Every morning is an opportunity to begin again.",
        "The telescope revealed galaxies millions of light years away.",
        "They danced until the last song ended.",
        # --- questions ---
        "Did you hear that sound?",
        "Where are you going tonight?",
        "Can you believe how quickly the years pass?",
        "Have you ever seen a shooting star?",
        "What time does the train arrive?",
        "Is there anything better than a quiet evening at home?",
        "Who left the window open?",
        "Why does the sky turn red at sunset?",
        # --- exclamations ---
        "What a beautiful morning!",
        "Run as fast as you can!",
        "That was absolutely incredible!",
        "Watch out for the step!",
        "I can't believe it worked!",
        "What a surprising turn of events!",
        # --- short utterances ---
        "Stop.",
        "She ran.",
        "It works.",
        "Come here.",
        "That's perfect.",
        "Not yet.",
        # --- numbers in text form ---
        "There were forty-two birds on the branch.",
        "The meeting starts at three fifteen in the afternoon.",
        "She counted one hundred and seven steps to the top.",
        "The temperature dropped to minus eight degrees overnight.",
        "He has lived here for thirty-five years.",
        "The package weighs two point five kilograms.",
        "About six thousand people attended the concert.",
        # --- phoneme-targeted: fricatives, clusters, nasals, plosive contrasts ---
        "The fish swam swiftly through the shallow stream.",
        "She shrieked with fright at the strange shape.",
        "The strengths of the structure were thoroughly tested.",
        "Philip and Vivian visited every fifth village.",
        "Many morning runners ran along the narrow lane.",
        "The big black bug bled blue blood before breakfast.",
        "Peter picked a peck of pickled peppers.",
        "She sells seashells by the seashore.",
        "The crisp crunch of the crust was clearly audible.",
        "Both breathed deeply through the thick evening mist.",
    ],
    "ko": [
        # --- declaratives ---
        "오늘 날씨가 정말 맑고 아름답습니다.",
        "그녀는 책을 읽으며 조용히 웃었습니다.",
        "봄이 되면 벚꽃이 활짝 핍니다.",
        "아이들이 공원에서 즐겁게 뛰어놀았습니다.",
        "음악은 우리의 감정을 자유롭게 합니다.",
        "산에 오르면 마음이 편안해집니다.",
        "별이 반짝이는 밤하늘을 바라보았습니다.",
        "그는 오랜 친구를 우연히 만났습니다.",
        "바람이 나뭇잎을 부드럽게 흔들었습니다.",
        "그녀의 목소리는 따뜻하고 부드러웠습니다.",
        "역사는 우리에게 많은 것을 가르쳐 줍니다.",
        "도시의 밤은 화려하고 분주합니다.",
        "강물이 조용히 흘러갑니다.",
        "그는 가족을 위해 맛있는 요리를 만들었습니다.",
        "과학은 세계를 이해하는 열쇠입니다.",
        "자연 속에서 진정한 휴식을 찾을 수 있습니다.",
        "친구들과 함께하는 시간이 소중합니다.",
        "그녀는 예술에 깊은 열정을 가지고 있습니다.",
        "꿈을 이루기 위해 열심히 노력합니다.",
        "독서는 마음을 풍요롭게 합니다.",
        "나무들이 가을빛으로 물들었습니다.",
        "행복은 작은 것들에서 찾을 수 있습니다.",
        # --- questions ---
        "지금 몇 시예요?",
        "내일 어디 가실 건가요?",
        "이 노래 들어본 적 있으세요?",
        "왜 하늘은 저녁에 붉게 물드는 걸까요?",
        "오늘 점심 뭐 드셨어요?",
        "이 책이 재미있나요?",
        "혹시 도움이 필요하신가요?",
        "그 소식을 벌써 들으셨나요?",
        # --- exclamations ---
        "정말 놀라운 일이에요!",
        "이렇게 예쁜 곳이 있다니!",
        "빨리 와 보세요!",
        "세상에, 믿을 수가 없어요!",
        "정말 잘하셨어요!",
        "아, 깜짝이야!",
        # --- short utterances ---
        "잠깐요.",
        "괜찮아요.",
        "알겠습니다.",
        "고마워요.",
        "맞아요.",
        "잠시만요.",
        # --- numbers in text form ---
        "회의는 오후 세 시 삼십 분에 시작합니다.",
        "버스가 오십 분 후에 도착합니다.",
        "그는 이십오 년째 이 도시에 살고 있습니다.",
        "책이 모두 삼백 육십 페이지입니다.",
        "기온이 영하 십이 도까지 내려갔습니다.",
        "약 육천 명이 공연장을 찾았습니다.",
        # --- phoneme-targeted: aspirates (ㅍ/ㅂ, ㅋ/ㄱ, ㅌ/ㄷ), tensed (ㅃ/ㅍ),
        #     fricatives (ㅅ/ㅆ), nasals (ㄴ/ㅁ/ㅇ), liquids (ㄹ) ---
        "파란 바람이 빠르게 불어옵니다.",
        "타고 다니는 기차가 크고 쾌적합니다.",
        "쌀쌀한 날씨에 따뜻한 차 한 잔이 좋습니다.",
        "나무 위에 새 한 마리가 노래하고 있습니다.",
        "달콤한 사탕을 먹으며 즐거운 시간을 보냈습니다.",
        "그는 강력한 목소리로 진실을 외쳤습니다.",
        "서울의 거리는 밤에도 활기가 넘칩니다.",
        "파도가 세차게 바위에 부딪혔습니다.",
        "따뜻한 봄날 꽃이 만개했습니다.",
        "할머니의 손길은 언제나 포근합니다.",
    ],
    "es": [
        # --- declaratives ---
        "El sol se pone lentamente sobre las montañas.",
        "Ella rió ante el chiste inesperado.",
        "La tecnología cambia todo, pero las personas siguen siendo las mismas.",
        "Él caminó por el bosque escuchando a los pájaros.",
        "El café estaba caliente y la mañana era fría.",
        "Los niños jugaron felizmente en el parque toda la tarde.",
        "La música tiene el poder de sanar las heridas más profundas.",
        "El científico descubrió algo notable en el laboratorio.",
        "Las estrellas brillan intensamente en una noche de invierno despejada.",
        "La antigua biblioteca tenía miles de historias olvidadas.",
        "La historia nos enseña lecciones que a menudo olvidamos.",
        "Una brisa suave agitó las hojas de otoño.",
        "El médico habló con calma y compasión.",
        "Las montañas nos desafían a alcanzar algo más grande.",
        "El silencio a veces puede decir más que las palabras.",
        "Él preparó una deliciosa comida para su familia.",
        "El río fluye tranquilamente por el antiguo valle.",
        "Cada mañana es una oportunidad para comenzar de nuevo.",
        "El telescopio reveló galaxias a millones de años luz.",
        "Bailaron hasta que terminó la última canción.",
        # --- questions ---
        "¿A qué hora llega el tren?",
        "¿Dónde has estado todo este tiempo?",
        "¿Puedes creer lo rápido que pasan los años?",
        "¿Has visto alguna vez una estrella fugaz?",
        "¿Quién dejó la ventana abierta?",
        "¿Por qué el cielo se vuelve rojo al atardecer?",
        "¿Necesitas ayuda con algo?",
        "¿Cuántas personas asistieron al evento?",
        # --- exclamations ---
        "¡Qué mañana tan hermosa!",
        "¡Corre lo más rápido que puedas!",
        "¡Eso fue absolutamente increíble!",
        "¡Cuidado con el escalón!",
        "¡No puedo creer que funcionó!",
        "¡Qué sorpresa tan inesperada!",
        # --- short utterances ---
        "Para.",
        "Ella corrió.",
        "Funciona.",
        "Ven aquí.",
        "Perfecto.",
        "Todavía no.",
        # --- numbers in text form ---
        "Había cuarenta y dos pájaros en la rama.",
        "La reunión empieza a las tres y cuarto de la tarde.",
        "Ella contó ciento siete escalones hasta la cima.",
        "La temperatura bajó a menos ocho grados durante la noche.",
        "Él ha vivido aquí durante treinta y cinco años.",
        "El paquete pesa dos kilos y medio.",
        "Alrededor de seis mil personas asistieron al concierto.",
        # --- phoneme-targeted: r/rr, b/v, c/z (seseo/ceceo), ll/y, j, ñ, diphthongs ---
        "El perro corrió rápidamente por el parque.",
        "La breve brisa brindó alivio bajo el brillante sol.",
        "Cervantes escribió una obra maravillosa sobre la vida española.",
        "La llama amarilla iluminó el valle en la noche.",
        "El viejo reloj tocaba suavemente cada hora.",
        "Juan gozaba de la frescura del agua junto al río.",
        "El niño pequeño soñaba con volar entre las nubes.",
        "Las rosas rojas florecen en el jardín cada primavera.",
        "Cinco cebras cruzaron la zona cercana al zoológico.",
        "Había una vez un rey valiente en una tierra lejana.",
    ],
    "fr": [
        # --- declaratives ---
        "Le soleil se couche lentement sur les montagnes lointaines.",
        "Elle rit à la blague inattendue.",
        "La technologie change tout, mais les gens restent les mêmes.",
        "Il marchait dans la forêt en écoutant les oiseaux.",
        "Le café était chaud et le matin était froid.",
        "Les enfants jouaient joyeusement dans le parc tout l'après-midi.",
        "La musique a le pouvoir de guérir les blessures les plus profondes.",
        "Le scientifique a découvert quelque chose de remarquable au laboratoire.",
        "Les étoiles scintillent brillamment par une nuit d'hiver claire.",
        "L'ancienne bibliothèque abritait des milliers d'histoires oubliées.",
        "L'histoire nous enseigne des leçons que nous oublions souvent.",
        "Une brise douce agitait les feuilles d'automne.",
        "Le médecin a parlé avec calme et compassion.",
        "Les montagnes nous poussent à atteindre quelque chose de plus grand.",
        "Le silence peut parfois en dire plus que les mots.",
        "Il a préparé un délicieux repas pour sa famille.",
        "La rivière coule tranquillement dans l'antique vallée.",
        "Chaque matin est une occasion de recommencer.",
        "Le télescope a révélé des galaxies à des millions d'années-lumière.",
        "Ils ont dansé jusqu'à la fin de la dernière chanson.",
        # --- questions ---
        "À quelle heure arrive le train?",
        "Où êtes-vous allé tout ce temps?",
        "Pouvez-vous croire comme les années passent vite?",
        "Avez-vous déjà vu une étoile filante?",
        "Qui a laissé la fenêtre ouverte?",
        "Pourquoi le ciel devient-il rouge au coucher du soleil?",
        "Avez-vous besoin d'aide?",
        "Combien de personnes ont assisté à l'événement?",
        # --- exclamations ---
        "Quelle belle matinée!",
        "Courez aussi vite que vous pouvez!",
        "C'était absolument incroyable!",
        "Attention à la marche!",
        "Je n'arrive pas à croire que ça a marché!",
        "Quelle surprise inattendue!",
        # --- short utterances ---
        "Arrêtez.",
        "Elle a couru.",
        "Ça marche.",
        "Venez ici.",
        "C'est parfait.",
        "Pas encore.",
        # --- numbers in text form ---
        "Il y avait quarante-deux oiseaux sur la branche.",
        "La réunion commence à quinze heures et quart.",
        "Elle a compté cent sept marches jusqu'au sommet.",
        "La température est descendue à moins huit degrés pendant la nuit.",
        "Il habite ici depuis trente-cinq ans.",
        "Le colis pèse deux kilos et demi.",
        "Environ six mille personnes ont assisté au concert.",
        # --- phoneme-targeted: nasals (an/en/on/in/un), liaison, r uvulaire,
        #     eu/œ, u vs ou, silent final consonants ---
        "Un bon vin blanc accompagne bien le repas.",
        "En entendant la chanson, il a senti son cœur s'emballer.",
        "Le jardin est plein de fleurs en pleine saison.",
        "Ils ont longtemps attendu sous un ciel sans nuage.",
        "La lune illumine doucement la fontaine du village.",
        "Son regard profond exprimait une grande tendresse.",
        "Il faut vraiment réfléchir avant de prendre une décision.",
        "Les feuilles tombent doucement sur le sol mouillé.",
        "Le bruit de la pluie sur les tuiles était apaisant.",
        "Chaque jour apporte son lot de surprises et de joies.",
    ],
    "pt": [
        # --- declaratives ---
        "O sol se põe lentamente sobre as montanhas distantes.",
        "Ela riu da piada inesperada.",
        "A tecnologia muda tudo, mas as pessoas permanecem as mesmas.",
        "Ele caminhou pela floresta ouvindo os pássaros.",
        "O café estava quente e a manhã estava fria.",
        "As crianças brincaram alegremente no parque a tarde toda.",
        "A música tem o poder de curar as feridas mais profundas.",
        "O cientista descobriu algo notável no laboratório.",
        "As estrelas brilham intensamente em uma noite de inverno clara.",
        "A antiga biblioteca tinha milhares de histórias esquecidas.",
        "A história nos ensina lições que frequentemente esquecemos.",
        "Uma brisa suave agitou as folhas de outono.",
        "O médico falou com calma e compaixão.",
        "As montanhas nos desafiam a alcançar algo maior.",
        "O silêncio às vezes pode dizer mais do que as palavras.",
        "Ele preparou uma refeição deliciosa para sua família.",
        "O rio flui tranquilamente pelo antigo vale.",
        "Cada manhã é uma oportunidade de recomeçar.",
        "O telescópio revelou galáxias a milhões de anos-luz.",
        "Eles dançaram até o fim da última música.",
        # --- questions ---
        "A que horas chega o trem?",
        "Onde você esteve todo esse tempo?",
        "Você consegue acreditar como os anos passam rápido?",
        "Você já viu uma estrela cadente?",
        "Quem deixou a janela aberta?",
        "Por que o céu fica vermelho ao pôr do sol?",
        "Você precisa de ajuda com alguma coisa?",
        "Quantas pessoas compareceram ao evento?",
        # --- exclamations ---
        "Que manhã linda!",
        "Corra o mais rápido que puder!",
        "Isso foi absolutamente incrível!",
        "Cuidado com o degrau!",
        "Não acredito que funcionou!",
        "Que surpresa inesperada!",
        # --- short utterances ---
        "Pare.",
        "Ela correu.",
        "Funciona.",
        "Venha aqui.",
        "Perfeito.",
        "Ainda não.",
        # --- numbers in text form ---
        "Havia quarenta e dois pássaros no galho.",
        "A reunião começa às três e quinze da tarde.",
        "Ela contou cento e sete degraus até o topo.",
        "A temperatura caiu para menos oito graus durante a noite.",
        "Ele mora aqui há trinta e cinco anos.",
        "O pacote pesa dois quilos e meio.",
        "Cerca de seis mil pessoas compareceram ao show.",
        # --- phoneme-targeted: nasals (ão/ã/em/ens), oral vs nasal vowels,
        #     lh, nh, rr, s/z voicing, ch/x, final reduction ---
        "O coração bate com força quando estamos apaixonados.",
        "As manhãs frias de inverno pedem um bom café quente.",
        "A minha irmã trabalha num armazém enorme na cidade.",
        "O lho do pescador brilhava ao ver o mar calmo.",
        "Chove muito em algumas regiões brasileiras no verão.",
        "O cachorro latiu três vezes antes de se deitar.",
        "Ela escolheu as flores mais belas para o jardim.",
        "O homem andou pelo caminho sinuoso em silêncio.",
        "Juntos, conseguimos superar os maiores desafios da vida.",
        "A voz suave da cantora emocionou toda a plateia.",
    ],
}


def create_synthetic_style_jitter(
    styles: list[dict[str, torch.Tensor]],
    jitter_amount: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Blend two randomly selected styles with dimension-wise alpha jitter."""
    s1, s2 = random.sample(styles, 2)
    alpha_base = torch.rand(1).item()
    result: dict[str, torch.Tensor] = {}
    for key in ("style_ttl", "style_dp"):
        t1, t2 = s1[key].float(), s2[key].float()
        alpha_vec = torch.clamp(
            alpha_base + torch.randn_like(t1) * jitter_amount, 0.0, 1.0
        )
        result[key] = alpha_vec * t1 + (1.0 - alpha_vec) * t2
    return result


def load_styles(styles_dir: Path) -> list[dict[str, torch.Tensor]]:
    styles = []
    for p in sorted(styles_dir.glob("*.json")):
        with p.open() as f:
            d = json.load(f)

        def _load(entry: dict) -> torch.Tensor:
            dims: list = entry.get("dims") or entry.get("size") or []
            return torch.tensor(entry["data"], dtype=torch.float32).reshape(*dims)

        style_ttl = d.get("style_ttl") or d.get("style_ttl_enc")
        style_dp = d.get("style_dp") or d.get("style_dur_prd")
        if style_ttl and style_dp:
            styles.append({"style_ttl": _load(style_ttl), "style_dp": _load(style_dp)})
    if not styles:
        raise RuntimeError(f"No valid style files found in {styles_dir}")
    _LOGGER.info("Loaded %d voice styles", len(styles))
    return styles


def build_latent_mask(latent_len: int) -> np.ndarray:
    return np.ones((1, 1, latent_len), dtype=np.float32)


def run_flow_matching(
    sessions: dict,
    text_ids: np.ndarray,
    text_mask: np.ndarray,
    style_ttl: np.ndarray,
    style_dp: np.ndarray,
    n_steps: int,
    sample_rate: int,
    base_chunk_size: int,
    compress_factor: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the full TTS inference pipeline and return (latent_144, audio)."""
    # 1. Encode text
    text_emb = sessions["text_encoder"].run(
        None,
        {"text_ids": text_ids, "style_ttl": style_ttl, "text_mask": text_mask},
    )[0]  # (1, 256, T_text)

    # 2. Predict duration (seconds)
    duration_arr = sessions["duration_predictor"].run(
        None,
        {"text_ids": text_ids, "style_dp": style_dp, "text_mask": text_mask},
    )[0]  # scalar
    duration_secs = float(duration_arr[0]) if duration_arr.ndim > 0 else float(duration_arr)

    # 3. Compute latent length
    wav_len = int(duration_secs * sample_rate)
    latent_size = base_chunk_size * compress_factor  # 512 * 6 = 3072
    latent_len = max(1, (wav_len + latent_size - 1) // latent_size)
    latent_mask = build_latent_mask(latent_len)

    # 4. Flow matching: Euler ODE with n_steps
    rng = np.random.default_rng(42)
    z = rng.standard_normal((1, 144, latent_len)).astype(np.float32)

    for step in range(1, n_steps + 1):
        current_step = np.array([step], dtype=np.float32)
        total_step = np.array([n_steps], dtype=np.float32)
        v = sessions["vector_estimator"].run(
            None,
            {
                "noisy_latent": z,
                "text_emb": text_emb,
                "style_ttl": style_ttl,
                "latent_mask": latent_mask,
                "text_mask": text_mask,
                "current_step": current_step,
                "total_step": total_step,
            },
        )[0]
        z = z + (1.0 / n_steps) * v

    # z is now the clean latent (1, 144, latent_len)
    # 5. Decode to audio
    audio = sessions["vocoder"].run(None, {"latent": z})[0]  # (1, T_audio) or (T_audio,)
    if audio.ndim == 1:
        audio = audio[np.newaxis, :]
    return z, audio


def compute_mel_spectrogram(
    audio_tensor: torch.Tensor,
    sample_rate: int,
    n_fft: int = 2048,
    win_length: int = 2048,
    hop_length: int = 512,
    n_mels: int = 228,
) -> torch.Tensor:
    """Compute log-mel spectrogram matching the preprocessor's parameters."""
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        power=1.0,
    )
    mel = mel_transform(audio_tensor.squeeze(0))  # (n_mels, T)
    mel = torch.log(mel.clamp(min=1e-5))
    return mel


def generate_golden_dataset(
    onnx_dir: Path,
    styles_dir: Path,
    output_dir: Path,
    pairs_per_lang: int,
    n_steps: int,
    jitter_amount: float,
    sample_rate: int,
    base_chunk_size: int,
    compress_factor: int,
) -> None:
    try:
        import onnxruntime as ort
    except ImportError:
        raise ImportError("onnxruntime is required. Install with: pip install onnxruntime-gpu")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load ONNX sessions
    _LOGGER.info("Loading ONNX models from %s", onnx_dir)
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sessions = {
        name: ort.InferenceSession(str(onnx_dir / f"{name}.onnx"), sess_opts, providers=providers)
        for name in ("text_encoder", "duration_predictor", "vector_estimator", "vocoder")
    }

    styles = load_styles(styles_dir)

    from supertonic_tts.models.modules.text_vectorizer import TextVectorizer
    vectorizer = TextVectorizer()

    manifest_path = output_dir / "golden_dataset.jsonl"
    total = 0
    failed = 0

    with manifest_path.open("w") as mf:
        for lang, prompts in PROMPTS.items():
            _LOGGER.info("Generating %d pairs for lang=%s", pairs_per_lang, lang)

            # Cycle through prompts deterministically
            prompt_cycle = [prompts[i % len(prompts)] for i in range(pairs_per_lang)]

            for idx, text in enumerate(prompt_cycle):
                pair_id = f"{lang}_{idx:04d}"
                audio_path = output_dir / f"{pair_id}_audio.pt"
                spect_path = output_dir / f"{pair_id}_spect.pt"
                latent_path = output_dir / f"{pair_id}_latent.pt"

                try:
                    # Tokenize
                    tokens, text_mask = vectorizer.tokenize([text], lang_seq=lang)
                    text_ids_np = tokens.numpy().astype(np.int64)      # (1, T_text)
                    text_mask_np = text_mask.numpy().astype(np.float32)  # (1, 1, T_text)

                    # Build jittered style
                    torch.manual_seed(total + idx)
                    random.seed(total + idx)
                    style = create_synthetic_style_jitter(styles, jitter_amount)
                    style_ttl_np = style["style_ttl"].numpy()  # (1, 50, 256) — batch dim already in JSON dims
                    style_dp_np = style["style_dp"].numpy()    # (1, 8, 16)

                    # Run ONNX pipeline
                    latent_np, audio_np = run_flow_matching(
                        sessions,
                        text_ids_np,
                        text_mask_np,
                        style_ttl_np,
                        style_dp_np,
                        n_steps,
                        sample_rate,
                        base_chunk_size,
                        compress_factor,
                    )

                    # Convert to tensors
                    latent_t = torch.from_numpy(latent_np).squeeze(0)  # (144, T_lat)
                    audio_t = torch.from_numpy(audio_np)               # (1, T_audio) or (T_audio,)
                    if audio_t.ndim == 1:
                        audio_t = audio_t.unsqueeze(0)
                    audio_t = audio_t.unsqueeze(0)  # (1, 1, T_audio)
                    # Normalize to [-1, 1]
                    peak = audio_t.abs().max().clamp(min=1e-6)
                    audio_norm_t = (audio_t / peak).squeeze(0)  # (1, T_audio)

                    # Compute mel spectrogram
                    spect_t = compute_mel_spectrogram(audio_norm_t, sample_rate)  # (n_mels, T_spect)

                    # Save tensors
                    torch.save(audio_norm_t, audio_path)
                    torch.save(spect_t, spect_path)
                    torch.save(latent_t, latent_path)

                    # Write manifest entry
                    entry = {
                        "audio_path": str(audio_path.resolve()),
                        "spect_path": str(spect_path.resolve()),
                        "latent_path": str(latent_path.resolve()),
                        "lang": lang,
                        "text": text,
                    }
                    mf.write(json.dumps(entry) + "\n")
                    total += 1

                    if total % 50 == 0:
                        _LOGGER.info("Generated %d/%d pairs", total, pairs_per_lang * len(PROMPTS))

                except Exception:
                    _LOGGER.exception("Failed on pair %s: %r", pair_id, text)
                    failed += 1

    _LOGGER.info("Done. Generated %d pairs (%d failed). Manifest: %s", total, failed, manifest_path)


def main() -> None:
    # One torch thread per process prevents OpenMP/MKL oversubscription when the
    # script is launched in parallel (e.g. multiple processes via xargs or GNU parallel).
    torch.set_num_threads(1)

    parser = argparse.ArgumentParser(
        description="Generate golden (audio, spectrogram, latent) pairs for distillation training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--onnx-dir", type=Path, default=Path("assets/onnx"))
    parser.add_argument("--styles-dir", type=Path, default=Path("assets/voice_styles"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pairs-per-lang", type=int, default=300)
    parser.add_argument("--n-steps", type=int, default=10)
    parser.add_argument("--jitter-amount", type=float, default=0.05)
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--base-chunk-size", type=int, default=512)
    parser.add_argument("--compress-factor", type=int, default=6)
    args = parser.parse_args()

    generate_golden_dataset(
        onnx_dir=args.onnx_dir,
        styles_dir=args.styles_dir,
        output_dir=args.output_dir,
        pairs_per_lang=args.pairs_per_lang,
        n_steps=args.n_steps,
        jitter_amount=args.jitter_amount,
        sample_rate=args.sample_rate,
        base_chunk_size=args.base_chunk_size,
        compress_factor=args.compress_factor,
    )


if __name__ == "__main__":
    main()
