import numpy as np
from typing import Dict, Optional, List
from modules.video_emotion import ALL_28, COMPANION_TONES

def fuse(
    text_result: Optional[Dict] = None,
    audio_result: Optional[Dict] = None,
    video_result: Optional[Dict] = None,
    weights: Dict[str, float] = {"text": 0.25, "audio": 0.35, "video": 0.40}
) -> Dict:
    """
    Fuses emotion data from up to 3 modalities.
    """
    available = {}
    if text_result and "scores" in text_result: available["text"] = text_result
    if audio_result and "scores" in audio_result: available["audio"] = audio_result
    if video_result and "scores" in video_result: available["video"] = video_result

    if not available:
        return _get_neutral_baseline()

    # Normalize active weights
    active_weights = {k: weights.get(k, 1.0) for k in available.keys()}
    total_w = sum(active_weights.values())
    active_weights = {k: v / total_w for k, v in active_weights.items()}

    # Fuse scores
    fused_scores = {e: 0.0 for e in ALL_28}
    for mod_name, data in available.items():
        w = active_weights[mod_name]
        for e in ALL_28:
            fused_scores[e] += data["scores"].get(e, 0.0) * w

    score_sum = sum(fused_scores.values())
    if score_sum > 0:
        fused_scores = {e: round(s / score_sum, 4) for e, s in fused_scores.items()}

    ranked = sorted(fused_scores.items(), key=lambda x: -x[1])
    dominant = ranked[0][0]

    # Fuse VAD
    fused_vad = {"valence": 0.0, "arousal": 0.0, "dominance": 0.0}
    for mod_name, data in available.items():
        w = active_weights[mod_name]
        vad = data.get("vad", {"valence": 0.0, "arousal": 0.0, "dominance": 0.0})
        fused_vad["valence"] += vad["valence"] * w
        fused_vad["arousal"] += vad["arousal"] * w
        fused_vad["dominance"] += vad["dominance"] * w

    fused_vad = {k: round(v, 3) for k, v in fused_vad.items()}

    # Sarcasm / Conflict analysis
    conflict = {"detected": False, "note": "", "text_valence": 0.0, "audio_valence": 0.0, "video_valence": 0.0, "gap": 0.0}
    
    if "text" in available:
        t_v = available["text"]["vad"]["valence"]
        conflict["text_valence"] = t_v
        
        if "audio" in available:
            a_v = available["audio"]["vad"]["valence"]
            conflict["audio_valence"] = a_v
            gap = t_v - a_v
            if t_v > 0.2 and a_v < -0.2:
                conflict.update({"detected": True, "note": "Audio tone is significantly more negative than text.", "gap": gap})
            elif t_v < -0.2 and a_v > 0.2:
                conflict.update({"detected": True, "note": "Audio tone is significantly more positive than text.", "gap": gap})
                
        if "video" in available and not conflict["detected"]:
            v_v = available["video"]["vad"]["valence"]
            conflict["video_valence"] = v_v
            gap = t_v - v_v
            if t_v > 0.2 and v_v < -0.2:
                conflict.update({"detected": True, "note": "Facial expression is significantly more negative than text.", "gap": gap})
            elif t_v < -0.2 and v_v > 0.2:
                conflict.update({"detected": True, "note": "Facial expression is significantly more positive than text.", "gap": gap})

    final_tone = COMPANION_TONES.get(dominant, COMPANION_TONES.get("neutral"))
    if conflict["detected"]:
        final_tone = "User is likely masking underlying emotions. Gently acknowledge the non-verbal tone instead of taking the words literally."

    return {
        "status": "success",
        "sources": list(available.keys()),
        "active_weights": active_weights,
        "scores": fused_scores,
        "dominant": dominant,
        "top5": [{"emotion": e, "score": s} for e, s in ranked[:5]],
        "vad": fused_vad,
        "conflict": conflict,
        "tone_guidance": final_tone,
    }


def _get_neutral_baseline() -> Dict:
    scores = {e: 0.0 for e in ALL_28}
    scores["neutral"] = 1.0
    return {
        "status": "warning_no_inputs",
        "scores": scores,
        "dominant": "neutral",
        "top5": [{"emotion": "neutral", "score": 1.0}],
        "vad": {"valence": 0.0, "arousal": 0.0, "dominance": 0.0},
        "conflict": {"detected": False},
        "tone_guidance": COMPANION_TONES.get("neutral", ""),
        "sources": [],
        "active_weights": {},
    }

class DriftTracker:
    def __init__(self, window=6):
        self.history = []
        self.window = window
        
    def add(self, fingerprint: Dict) -> Dict:
        vad = fingerprint.get("vad")
        if not vad: return {"drift": "insufficient_data"}
        
        self.history.append((vad["valence"], vad["arousal"]))
        if len(self.history) > self.window:
            self.history.pop(0)
            
        if len(self.history) < 3:
            return {"drift": "insufficient_data", "note": "Collecting baseline...", "v_delta": 0.0, "a_delta": 0.0}
            
        recent = self.history[-1]
        older = self.history[0]
        
        v_delta = recent[0] - older[0]
        a_delta = recent[1] - older[1]
        
        threshold = 0.3
        drift_type = "stable"
        note = "Emotional state is stable."
        
        if v_delta > threshold:
            drift_type = "improving"
            note = "User's mood is warming/improving."
        elif v_delta < -threshold:
            drift_type = "declining"
            note = "User's mood is cooling/declining."
            
        if a_delta > threshold:
            drift_type = "activating"
            note += " Energy is rising."
        elif a_delta < -threshold:
            drift_type = "calming"
            note += " Energy is lowering/calming."
            
        if abs(v_delta) <= threshold and abs(a_delta) <= threshold:
            drift_type = "stable"
            
        return {
            "drift": drift_type,
            "note": note,
            "v_delta": round(v_delta, 3),
            "a_delta": round(a_delta, 3)
        }
