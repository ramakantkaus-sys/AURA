from transformers import pipeline
import torch

DEVICE = 0 if torch.cuda.is_available() else -1

# GoEmotions has 28 labels — this model supports safetensors so it passes the security check!
classifier = pipeline(
    "text-classification",
    model="SamLowe/roberta-base-go_emotions",
    return_all_scores=True,
    device=DEVICE
)

# VAD coordinates for all 28 emotions
VAD = {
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


def predict(text: str) -> dict:
    """
    Run BERT GoEmotions on text.
    Returns full 28-label scores + fingerprint (top3, VAD, tone).
    """
    raw = classifier(text)[0]  # list of {label, score}
    if isinstance(raw, dict):  # if it's a single dict instead of a list
        raw = [raw]
    scores = {r["label"]: round(r["score"], 4) for r in raw}

    # Sort by score descending
    ranked = sorted(scores.items(), key=lambda x: -x[1])
    top3 = ranked[:3]
    dominant = top3[0][0]

    # Compute VAD from weighted average across all 28
    valence  = sum(scores[e] * VAD[e]["v"] for e in scores)
    arousal  = sum(scores[e] * VAD[e]["a"] for e in scores)
    dominance = sum(scores[e] * VAD[e]["d"] for e in scores)

    return {
        "text": text,
        "scores": scores,
        "dominant": dominant,
        "top3": [{"emotion": e, "score": round(s, 4)} for e, s in top3],
        "vad": {
            "valence":   round(valence, 3),
            "arousal":   round(arousal, 3),
            "dominance": round(dominance, 3),
        },
        "tone_guidance": COMPANION_TONES[dominant],
    }