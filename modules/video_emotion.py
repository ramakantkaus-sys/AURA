import cv2
import numpy as np
import time
from fer import FER

# Initialize FER with MTCNN detector — significantly more accurate
# than the default OpenCV haar cascade
detector = FER(mtcnn=True)

FER_TO_GOEMOTION = {
    "angry": {
        "anger": 0.50, "annoyance": 0.25,
        "disgust": 0.15, "disapproval": 0.10,
    },
    "disgust": {
        "disgust": 0.55, "disapproval": 0.25,
        "annoyance": 0.10, "anger": 0.10,
    },
    "fear": {
        "fear": 0.50, "nervousness": 0.30,
        "surprise": 0.10, "confusion": 0.10,
    },
    "happy": {
        "joy": 0.40, "excitement": 0.25,
        "amusement": 0.20, "pride": 0.15,
    },
    "sad": {
        "sadness": 0.40, "grief": 0.25,
        "disappointment": 0.20, "remorse": 0.15,
    },
    "surprise": {
        "surprise": 0.45, "realization": 0.25,
        "excitement": 0.20, "confusion": 0.10,
    },
    "neutral": {
        "neutral": 0.55, "curiosity": 0.20,
        "approval": 0.15, "realization": 0.10,
    },
}

ALL_28 = [
    "admiration", "amusement", "anger", "annoyance", "approval",
    "caring", "confusion", "curiosity", "desire", "disappointment",
    "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness",
    "surprise", "neutral"
]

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


def _expand_fer_to_28(fer_scores: dict) -> dict:
    scores_28 = {e: 0.0 for e in ALL_28}
    total = sum(fer_scores.values())
    if total <= 0:
        scores_28["neutral"] = 1.0
        return scores_28

    normalized = {k: v / total for k, v in fer_scores.items()}
    for fer_label, fer_prob in normalized.items():
        mapping = FER_TO_GOEMOTION.get(fer_label, {"neutral": 1.0})
        for emotion, weight in mapping.items():
            if emotion in scores_28:
                scores_28[emotion] += fer_prob * weight

    total_28 = sum(scores_28.values())
    if total_28 > 0:
        scores_28 = {e: round(v / total_28, 4) for e, v in scores_28.items()}
    return scores_28


def _compute_vad(scores: dict) -> dict:
    v = sum(scores[e] * VAD_MAP[e]["v"] for e in scores)
    a = sum(scores[e] * VAD_MAP[e]["a"] for e in scores)
    d = sum(scores[e] * VAD_MAP[e]["d"] for e in scores)
    return {
        "valence":   round(v, 3),
        "arousal":   round(a, 3),
        "dominance": round(d, 3),
    }


def _build_fingerprint(scores_28: dict) -> dict:
    ranked   = sorted(scores_28.items(), key=lambda x: -x[1])
    top3     = ranked[:3]
    dominant = top3[0][0]
    return {
        "source":        "video",
        "scores":        scores_28,
        "dominant":      dominant,
        "top3":          [{"emotion": e, "score": s} for e, s in top3],
        "vad":           _compute_vad(scores_28),
        "tone_guidance": COMPANION_TONES[dominant],
    }


def predict_from_frame(frame: np.ndarray) -> dict:
    """Single frame prediction."""
    result = detector.detect_emotions(frame)

    if not result:
        # No face — return neutral
        scores_28 = {e: 0.0 for e in ALL_28}
        scores_28["neutral"] = 1.0
        return _build_fingerprint(scores_28)

    # Take the face with highest detection confidence
    best = max(result, key=lambda x: max(x["emotions"].values()))
    fer_scores = best["emotions"]
    
    # FER sometimes returns very low confidence across the board (e.g., all < 0.1)
    # If the max emotion score is under 0.15, force it to neutral to avoid noise
    if max(fer_scores.values()) < 0.15:
        scores_28 = {e: 0.0 for e in ALL_28}
        scores_28["neutral"] = 1.0
        return _build_fingerprint(scores_28)

    # Deepen the contrast by squaring the probabilities before expansion
    # This prevents 'neutral' from bleeding into 'sad' and 'happy' too heavily
    sharpened = {k: v**2 for k, v in fer_scores.items()}

    scores_28  = _expand_fer_to_28(sharpened)
    return _build_fingerprint(scores_28)


def capture_and_predict(duration: int = 3) -> dict:
    """
    Capture webcam frames for N seconds.
    Averages scores across all frames for a stable prediction.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    # Warm up camera — first few frames are often dark
    for _ in range(5):
        cap.read()

    print(f"[video_emotion] Capturing {duration}s of video...")
    all_scores  = {e: [] for e in ALL_28}
    frame_count = 0
    start       = time.time()

    while time.time() - start < duration:
        ret, frame = cap.read()
        if not ret:
            continue

        result = predict_from_frame(frame)
        for emotion, score in result["scores"].items():
            all_scores[emotion].append(score)
        frame_count += 1
        # No artificial sleep needed, let OpenCV process as fast as it reads

    cap.release()
    print(f"[video_emotion] Analysed {frame_count} frames.")

    avg_scores = {
        e: round(float(np.mean(v)), 4) if v else 0.0
        for e, v in all_scores.items()
    }
    total = sum(avg_scores.values())
    if total > 0:
        avg_scores = {e: round(v / total, 4) for e, v in avg_scores.items()}

    result = _build_fingerprint(avg_scores)
    result["frames_analysed"] = frame_count
    return result


def live_preview(duration: int = 10):
    """
    Webcam window with live emotion overlay.
    Press Q to quit early.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    # Warm up
    for _ in range(5):
        cap.read()

    print(f"[video_emotion] Live preview — {duration}s. Press Q to quit.")
    start      = time.time()
    last_label = "detecting..."
    last_vad   = ""

    while time.time() - start < duration:
        ret, frame = cap.read()
        if not ret:
            break

        result  = predict_from_frame(frame)
        dominant = result["dominant"].upper()
        vad      = result["vad"]

        last_label = dominant
        last_vad   = (f"V:{vad['valence']:+.2f} "
                      f"A:{vad['arousal']:+.2f} "
                      f"D:{vad['dominance']:+.2f}")

        # Draw face box if FER found one
        raw = detector.detect_emotions(frame)
        if raw:
            box = raw[0]["box"]
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (100, 220, 100), 2)

        # Overlay labels
        cv2.putText(frame, last_label, (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 220, 100), 2)
        cv2.putText(frame, last_vad, (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.imshow("Emotion Companion — Video", frame)

        # waitKey(30) is critical on Windows — gives the window
        # event loop enough time to render and stay open
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    # Force window close on Windows
    cv2.waitKey(1)