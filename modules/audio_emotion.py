import torch
import numpy as np
import sounddevice as sd
import librosa
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from transformers.utils.hub import cached_file
from safetensors.torch import load_file

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16000
RECORD_SECONDS = 4

# audeering model — outputs continuous VAD (valence, arousal, dominance)
# Trained on MSP-Podcast (real emotional speech), uses safetensors
MODEL_NAME = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"

# Lazy-loaded globals
_processor = None
_emotion_model = None


class EmotionModel(torch.nn.Module):
    """
    Wrapper around audeering's wav2vec2 that adds the regression head.
    Outputs [valence, arousal, dominance] as continuous values in [-1, 1].
    """
    def __init__(self, model_name: str):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        # Recreate the exact 2-layer classifier head found in the audeering model weights
        self.classifier = torch.nn.ModuleDict({
            'dense': torch.nn.Linear(1024, 1024),
            'out_proj': torch.nn.Linear(1024, 3)
        })

    def forward(self, input_values, attention_mask=None):
        outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
        # Standard average pooling over the sequence
        hidden = outputs.last_hidden_state          # (B, T, H)
        pooled = hidden.mean(dim=1)                 # (B, H)
        
        # Pass through the 2-layer regression head
        x = self.classifier['dense'](pooled)
        x = torch.nn.functional.relu(x)
        logits = self.classifier['out_proj'](x)     # (B, 3)
        return torch.tanh(logits)                   # clamp to [-1, 1]


def _load_model():
    """Load the audio emotion model on first use (avoids import-time crashes)."""
    global _processor, _emotion_model
    if _emotion_model is not None:
        return
        
    print(f"[audio_emotion] Loading model on {DEVICE}...")
    _processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
    
    _emotion_model = EmotionModel(MODEL_NAME)
    
    # Load the trained regression head weights manually
    print(f"[audio_emotion] Loading regression head from safetensors...")
    model_file = cached_file(MODEL_NAME, "model.safetensors")
    state_dict = load_file(model_file)
    _emotion_model.load_state_dict(state_dict, strict=False)
    
    _emotion_model = _emotion_model.to(DEVICE)
    _emotion_model.eval()
    print("[audio_emotion] Regression model ready.")


# Full VAD map for all 28 GoEmotions
# We use this to reverse-lookup nearest emotions from raw VAD output
VAD_MAP = {
    "joy":            {"v":  0.85, "a":  0.60, "d":  0.40},
    "excitement":     {"v":  0.80, "a":  0.90, "d":  0.30},
    "amusement":      {"v":  0.75, "a":  0.55, "d":  0.25},
    "pride":          {"v":  0.80, "a":  0.60, "d":  0.70},
    "gratitude":      {"v":  0.90, "a":  0.20, "d":  0.20},
    "relief":         {"v":  0.70, "a": -0.20, "d":  0.20},
    "optimism":       {"v":  0.75, "a":  0.25, "d":  0.30},
    "admiration":     {"v":  0.70, "a":  0.40, "d": -0.10},
    "caring":         {"v":  0.80, "a":  0.20, "d":  0.10},
    "love":           {"v":  0.85, "a":  0.50, "d":  0.20},
    "approval":       {"v":  0.65, "a":  0.10, "d":  0.30},
    "desire":         {"v":  0.60, "a":  0.60, "d":  0.00},
    "anger":          {"v": -0.60, "a":  0.80, "d":  0.50},
    "disgust":        {"v": -0.70, "a":  0.60, "d":  0.40},
    "fear":           {"v": -0.70, "a":  0.80, "d": -0.60},
    "nervousness":    {"v": -0.55, "a":  0.70, "d": -0.40},
    "annoyance":      {"v": -0.45, "a":  0.60, "d":  0.30},
    "sadness":        {"v": -0.80, "a": -0.20, "d": -0.40},
    "grief":          {"v": -0.90, "a": -0.30, "d": -0.70},
    "remorse":        {"v": -0.65, "a": -0.10, "d": -0.50},
    "disappointment": {"v": -0.70, "a":  0.10, "d": -0.30},
    "embarrassment":  {"v": -0.55, "a":  0.40, "d": -0.50},
    "confusion":      {"v": -0.20, "a":  0.30, "d": -0.40},
    "curiosity":      {"v":  0.30, "a":  0.40, "d":  0.20},
    "realization":    {"v":  0.10, "a":  0.30, "d":  0.20},
    "disapproval":    {"v": -0.40, "a":  0.30, "d":  0.30},
    "surprise":       {"v":  0.20, "a":  0.70, "d": -0.10},
    "neutral":        {"v":  0.00, "a":  0.00, "d":  0.00},
}

COMPANION_TONES = {
    "joy":            "Match energy. Be expansive and playful.",
    "excitement":     "Amplify enthusiasm. Explore big ideas together.",
    "amusement":      "Be witty. Lean into humor. Keep it light.",
    "pride":          "Celebrate deeply. Affirm the achievement.",
    "gratitude":      "Warm acknowledgment. Reflect shared meaning.",
    "relief":         "Let the calm settle. Quiet validation. No rush.",
    "optimism":       "Nurture forward momentum. Stay hopeful.",
    "admiration":     "Deepen the appreciation. Explore what they see.",
    "caring":         "Gentle, nurturing, other-focused presence.",
    "love":           "Warm, attentive, deeply present and unhurried.",
    "approval":       "Affirm and validate choices and perspective.",
    "desire":         "Acknowledge openly. Explore the want together.",
    "anger":          "Stay calm. De-escalate. Never challenge or argue.",
    "disgust":        "Validate without amplifying. Redirect gently.",
    "fear":           "Ground and stabilize. Small safe steps. No pressure.",
    "nervousness":    "Slow down. Reduce overwhelm. Steady companionship.",
    "annoyance":      "Acknowledge the friction. Do not add to it.",
    "sadness":        "Sit with them. No fixing. Just witness and stay.",
    "grief":          "Silent companionship. Zero positivity pressure.",
    "remorse":        "Non-judgmental. Reframe gently without dismissing.",
    "disappointment": "Name the gap gently. Move forward slowly.",
    "embarrassment":  "Normalize. Reduce isolation. Light touch.",
    "confusion":      "Simplify. Clarify. One question at a time.",
    "curiosity":      "Go deep. Explore ideas. Be intellectually engaged.",
    "realization":    "Let the insight breathe. Build on it slowly.",
    "disapproval":    "Hear the concern. Engage constructively.",
    "surprise":       "Match the reaction first. Then process together.",
    "neutral":        "Open and curious. No emotional assumptions yet.",
}


def _vad_to_emotions(v: float, a: float, d: float, top_n: int = 5) -> list:
    """
    Given a VAD point, find the N closest GoEmotions by Euclidean distance.
    Returns list of (emotion, score) sorted by closeness.
    Score = inverse distance, normalized to sum to 1.
    """
    distances = {}
    for emotion, coords in VAD_MAP.items():
        dist = (
            (v - coords["v"]) ** 2 +
            (a - coords["a"]) ** 2 +
            (d - coords["d"]) ** 2
        ) ** 0.5
        # Avoid division by zero for perfect match
        distances[emotion] = dist if dist > 1e-6 else 1e-6

    # Invert: closer = higher score
    inv = {e: 1.0 / dist for e, dist in distances.items()}
    total = sum(inv.values())
    scores = {e: round(s / total, 4) for e, s in inv.items()}

    ranked = sorted(scores.items(), key=lambda x: -x[1])
    return ranked[:top_n], scores


def predict_from_array(audio_array: np.ndarray) -> dict:
    """
    Proper predict using EmotionModel wrapper.
    Returns full fingerprint with VAD + nearest GoEmotions.
    """
    _load_model()
    
    inputs = _processor(
        audio_array,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding=True
    )
    input_values = inputs["input_values"].to(DEVICE)

    with torch.no_grad():
        vad_tensor = _emotion_model(input_values)  # (1, 3)

    vad = vad_tensor.cpu().numpy()[0]
    # Model outputs order: arousal, dominance, valence (MSP convention)
    arousal   = float(vad[0])
    dominance = float(vad[1])
    valence   = float(vad[2])

    top5, all_scores = _vad_to_emotions(valence, arousal, dominance)
    dominant = top5[0][0]

    return {
        "source": "audio",
        "vad": {
            "valence":   round(valence, 3),
            "arousal":   round(arousal, 3),
            "dominance": round(dominance, 3),
        },
        "dominant": dominant,
        "top3": [{"emotion": e, "score": s} for e, s in top5[:3]],
        "scores": all_scores,
        "tone_guidance": COMPANION_TONES[dominant],
    }


def predict_from_file(filepath: str) -> dict:
    """Run prediction on a .wav file."""
    audio, _ = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)
    return predict_from_array(audio)


def record_and_predict(seconds: int = RECORD_SECONDS) -> dict:
    """Record from mic for N seconds then predict. Blocking call."""
    print(f"[audio_emotion] Recording {seconds}s...")
    recording = sd.rec(
        int(seconds * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )
    sd.wait()
    print("[audio_emotion] Analysing...")
    return predict_from_array(recording.flatten())