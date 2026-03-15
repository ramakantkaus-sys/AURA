<div align="center">

# 🧠 AURA — Affective Understanding & Response Architecture

### *An AI that doesn't just hear your words — it reads your voice, watches your face, and responds to what you actually feel.*

Built with PyTorch · HuggingFace Transformers · FastAPI · Claude Opus 4.5

---

</div>

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [The 28-Emotion Taxonomy](#the-28-emotion-taxonomy)
- [Modality 1 — Text Emotion Engine](#modality-1--text-emotion-engine)
- [Modality 2 — Audio Emotion Engine](#modality-2--audio-emotion-engine)
- [Modality 3 — Video Emotion Engine](#modality-3--video-emotion-engine)
- [The VAD Psychological Space](#the-vad-psychological-space)
- [Multimodal Late Fusion Engine](#multimodal-late-fusion-engine)
- [The Companion Engine](#the-companion-engine)
- [Real-Time WebSocket Pipeline](#real-time-websocket-pipeline)
- [Frontend Interface](#frontend-interface)
- [Project Structure](#project-structure)
- [Environment & Setup](#environment--setup)
- [Technical Challenges Overcome](#technical-challenges-overcome)

---

## Overview

Most AI chatbots respond to *what you type*. This system responds to *what you feel*.

It simultaneously processes three streams of human expression — text semantics, vocal tone, and facial expressions — fuses them into a single psychological fingerprint, detects sarcasm and emotional drift over time, and feeds all of this into a generative LLM that adapts its tone, pacing, and depth sentence-by-sentence.

The result is a companion that can tell the difference between someone who *says* "I'm fine" and someone who actually *is* fine.

---

## System Architecture

```mermaid
graph TB
    subgraph Frontend["🖥️ Frontend (WebSocket Client)"]
        UI["Chat Interface"]
        CAM["Webcam Capture"]
        MIC["Mic Recording"]
    end

    subgraph Backend["⚙️ FastAPI Backend"]
        WS["WebSocket Handler<br/>backend.py"]

        subgraph Engines["Sensory Engines"]
            TE["🧠 Text Engine<br/>text_emotion.py"]
            AE["🎙️ Audio Engine<br/>audio_emotion.py"]
            VE["👁️ Video Engine<br/>video_emotion.py"]
        end

        FE["🧬 Fusion Engine<br/>fusion.py"]
        DT["📊 Drift Tracker"]
        CE["🗣️ Companion Engine<br/>companion.py"]
    end

    subgraph External["External Services"]
        CLAUDE["Claude Opus 4.5<br/>Anthropic API"]
    end

    UI -->|"Text + Audio B64 + Frame B64"| WS
    WS --> TE
    WS --> AE
    WS --> VE
    TE -->|"28 Scores + VAD"| FE
    AE -->|"28 Scores + VAD"| FE
    VE -->|"28 Scores + VAD"| FE
    FE -->|"Fused Fingerprint"| DT
    DT -->|"Drift Metadata"| CE
    FE -->|"Conflict Detection"| CE
    CE -->|"System Prompt + Fingerprint"| CLAUDE
    CLAUDE -->|"Emotionally Calibrated Reply"| WS
    WS -->|"Reply + Emotion State + VAD"| UI
```

### Data Flow (Per Message)

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant B as Backend
    participant T as Text Engine
    participant A as Audio Engine
    participant V as Video Engine
    participant FU as Fusion Engine
    participant C as Companion (Claude)

    U->>F: Types message + optional voice/camera
    F->>B: JSON via WebSocket {text, audio_b64, frame_b64}
    
    par Parallel Processing
        B->>T: Classify text → 28 emotions + VAD
        B->>A: Decode WAV → wav2vec2 → VAD → Euclidean map → 28 emotions
        B->>V: Decode JPEG → MTCNN + FER → 7 emotions → expand → 28 emotions
    end

    T-->>FU: Text fingerprint
    A-->>FU: Audio fingerprint
    V-->>FU: Video fingerprint

    FU->>FU: Weighted fusion (25/35/40)
    FU->>FU: Sarcasm / conflict detection
    FU->>FU: Drift tracking (rolling window of 6)
    
    FU->>C: Fused fingerprint + conflict + drift
    C->>C: Build system prompt with emotional context
    C-->>B: Emotionally calibrated response
    B-->>F: {reply, dominant, top5, vad, tone, conflict, drift}
    F-->>U: Display response + update emotion panel
```

---

## The 28-Emotion Taxonomy

The entire system operates on the **GoEmotions** taxonomy — 28 fine-grained psychological emotions developed by Google Research. Every modality (text, audio, video) ultimately produces a probability distribution across these exact 28 labels:

| Positive | Negative | Ambiguous |
|----------|----------|-----------|
| Joy | Anger | Surprise |
| Excitement | Disgust | Confusion |
| Amusement | Fear | Realization |
| Pride | Nervousness | Curiosity |
| Gratitude | Annoyance | Neutral |
| Relief | Sadness | |
| Optimism | Grief | |
| Admiration | Remorse | |
| Caring | Disappointment | |
| Love | Disapproval | |
| Approval | Embarrassment | |
| Desire | | |

This shared vocabulary is what makes multimodal fusion possible — all three engines speak the same emotional language.

---

## Modality 1 — Text Emotion Engine

**File:** `modules/text_emotion.py`  
**Model:** [`SamLowe/roberta-base-go_emotions`](https://huggingface.co/SamLowe/roberta-base-go_emotions)

### How It Works

```mermaid
graph LR
    A["User Text<br/>'I'm so exhausted'"] --> B["RoBERTa<br/>Tokenizer"]
    B --> C["RoBERTa<br/>Encoder"]
    C --> D["Classification Head<br/>28 Softmax Outputs"]
    D --> E["Emotion Scores<br/>sadness: 0.72<br/>disappointment: 0.15<br/>annoyance: 0.08<br/>..."]
    E --> F["Weighted VAD<br/>V: -0.62 A: -0.08 D: -0.31"]
```

1. **Input:** Raw user text string.
2. **Classification:** The pre-trained RoBERTa model classifies the text across all 28 GoEmotions simultaneously, producing a probability for each.
3. **VAD Computation:** Each of the 28 emotions has a pre-defined coordinate in 3D VAD space. The final VAD is a weighted sum across all 28 scores:

```
Valence   = Σ (score[emotion] × VAD_MAP[emotion].v)
Arousal   = Σ (score[emotion] × VAD_MAP[emotion].a)
Dominance = Σ (score[emotion] × VAD_MAP[emotion].d)
```

4. **Tone Guidance:** The dominant emotion maps to a pre-written companion instruction (e.g., `sadness → "Sit with them. No fixing. Just witness and stay."`).

### Why This Model?

- Natively supports `safetensors` format — bypasses the 2025 PyTorch `torch.load` security vulnerability that blocks older `.bin` weight files.
- Trained specifically on the 28-label GoEmotions dataset, unlike generic sentiment models limited to positive/negative/neutral.
- Runs on GPU via CUDA for real-time inference.

---

## Modality 2 — Audio Emotion Engine

**File:** `modules/audio_emotion.py`  
**Model:** [`audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim)

### How It Works

```mermaid
graph LR
    A["Raw Audio<br/>16kHz Float32"] --> B["Wav2Vec2<br/>Processor"]
    B --> C["Wav2Vec2 Base<br/>Feature Extractor"]
    C --> D["Custom Regression Head<br/>Dense(1024→1024) + ReLU<br/>Out(1024→3) + Tanh"]
    D --> E["Raw VAD Output<br/>A: +0.31 D: +0.30 V: +0.20"]
    E --> F["Euclidean Distance<br/>to all 28 Emotions<br/>in 3D VAD Space"]
    F --> G["28-Emotion Scores<br/>+ Ranked Top 5"]
```

### The Custom PyTorch Regression Head

The standard HuggingFace `AutoModel` cannot load this model's regression head because the layer names (`classifier.dense`, `classifier.out_proj`) are structured differently than what the auto-loader expects. We reverse-engineered the `.safetensors` file and built a custom wrapper:

```python
class EmotionModel(torch.nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        self.classifier = torch.nn.ModuleDict({
            'dense':    torch.nn.Linear(1024, 1024),
            'out_proj': torch.nn.Linear(1024, 3)
        })

    def forward(self, input_values, attention_mask=None):
        outputs = self.wav2vec2(input_values, attention_mask)
        pooled  = outputs.last_hidden_state.mean(dim=1)
        x       = F.relu(self.classifier['dense'](pooled))
        logits  = self.classifier['out_proj'](x)
        return torch.tanh(logits)  # Clamp to [-1, 1]
```

The safetensors weights are then explicitly mapped into these layers via `load_state_dict(strict=False)`.

### The Euclidean VAD Mapping

This model outputs **continuous** VAD, not categorical labels. But the rest of the system operates on 28 discrete emotions. The bridge is a **Euclidean distance mapping**:

```mermaid
graph TD
    A["Audio VAD Point<br/>(V: +0.20, A: +0.31, D: +0.30)"] --> B["Plot in 3D<br/>Psychological Space"]
    B --> C["Calculate Euclidean Distance<br/>to all 28 emotion coordinates"]
    C --> D["Invert Distances<br/>closer = higher score"]
    D --> E["Normalize to Sum = 1.0"]
    E --> F["Top 5 Nearest Emotions<br/>curiosity: 0.18<br/>approval: 0.14<br/>optimism: 0.12<br/>realization: 0.11<br/>amusement: 0.09"]
```

**Mathematical Formula:**

```
distance(emotion) = √[(v - v_e)² + (a - a_e)² + (d - d_e)²]
score(emotion)    = (1 / distance) / Σ(1 / all_distances)
```

### Why This Model?

- Trained on **MSP-Podcast** — real conversational and podcast speech, not acted theatrical speech.
- Outputs continuous psychological dimensions rather than forcing voice into rigid categorical boxes.
- Uses `safetensors` architecture, bypassing PyTorch security restrictions.

---

## Modality 3 — Video Emotion Engine

**File:** `modules/video_emotion.py`  
**Model:** `fer` library with **MTCNN** face detector

### How It Works

```mermaid
graph LR
    A["Webcam Frame<br/>JPEG → numpy"] --> B["MTCNN<br/>Face Detection"]
    B --> C["FER Model<br/>7 Basic Emotions"]
    C --> D["Contrast Enhancement<br/>p² Squaring"]
    D --> E["Weighted Expansion<br/>7 → 28 Emotions"]
    E --> F["VAD Computation<br/>+ Tone Guidance"]
```

### MTCNN Face Detection

We replaced the default OpenCV Haar Cascade detector with **MTCNN (Multi-task Cascaded Convolutional Networks)** — a deep learning face detector that handles:
- Low-light conditions
- Off-angle faces
- Partially occluded faces

Running through PyTorch on the RTX 4060 GPU, the pipeline processes **~30 FPS** without stuttering.

### 7-to-28 Emotion Expansion

The FER model outputs 7 basic emotions. We expand them into the 28 GoEmotions using a weighted expansion matrix:

```mermaid
graph LR
    subgraph FER Output
        H["Happy: 0.85"]
    end
    subgraph GoEmotions Expansion
        J["Joy: 40%"]
        E["Excitement: 25%"]
        AM["Amusement: 20%"]
        P["Pride: 15%"]
    end
    H --> J
    H --> E
    H --> AM
    H --> P
```

| FER Label | → GoEmotions Expansion |
|-----------|----------------------|
| **Happy** | Joy (40%), Excitement (25%), Amusement (20%), Pride (15%) |
| **Sad** | Sadness (40%), Grief (25%), Disappointment (20%), Remorse (15%) |
| **Angry** | Anger (50%), Annoyance (25%), Disgust (15%), Disapproval (10%) |
| **Fear** | Fear (50%), Nervousness (30%), Surprise (10%), Confusion (10%) |
| **Disgust** | Disgust (55%), Disapproval (25%), Annoyance (10%), Anger (10%) |
| **Surprise** | Surprise (45%), Realization (25%), Excitement (20%), Confusion (10%) |
| **Neutral** | Neutral (55%), Curiosity (20%), Approval (15%), Realization (10%) |

### Contrast Enhancement (p² Squaring)

Raw FER probabilities tend to spread thinly across all 7 labels, with "Neutral" dominating. We apply an algebraic squaring function before expansion:

```
sharpened_score = raw_score²
```

This acts as a **noise gate**: micro-fluctuations (0.05² = 0.0025) are silenced, while intentional expressions (0.7² = 0.49) are strongly amplified.

---

## The VAD Psychological Space

**VAD (Valence, Arousal, Dominance)** is a well-established dimensional model from affective science. Every emotion can be plotted as a point in this 3D space:

```mermaid
graph TD
    subgraph VAD Space
        direction TB
        V["Valence (V)<br/>-1.0 ← Pain, Loss → +1.0 Warmth, Joy"]
        A["Arousal (A)<br/>-1.0 ← Flat, Exhausted → +1.0 Agitated, Urgent"]
        D["Dominance (D)<br/>-1.0 ← Helpless, Trapped → +1.0 Grounded, Capable"]
    end
```

### Complete VAD Coordinate Map

| Emotion | Valence | Arousal | Dominance |
|---------|---------|---------|-----------|
| Joy | +0.85 | +0.60 | +0.40 |
| Excitement | +0.80 | +0.90 | +0.30 |
| Amusement | +0.75 | +0.55 | +0.25 |
| Pride | +0.80 | +0.60 | +0.70 |
| Gratitude | +0.90 | +0.20 | +0.20 |
| Relief | +0.70 | -0.20 | +0.20 |
| Optimism | +0.75 | +0.25 | +0.30 |
| Admiration | +0.70 | +0.40 | -0.10 |
| Caring | +0.80 | +0.20 | +0.10 |
| Love | +0.85 | +0.50 | +0.20 |
| Approval | +0.65 | +0.10 | +0.30 |
| Desire | +0.60 | +0.60 | +0.00 |
| Anger | -0.60 | +0.80 | +0.50 |
| Disgust | -0.70 | +0.60 | +0.40 |
| Fear | -0.70 | +0.80 | -0.60 |
| Nervousness | -0.55 | +0.70 | -0.40 |
| Annoyance | -0.45 | +0.60 | +0.30 |
| Sadness | -0.80 | -0.20 | -0.40 |
| Grief | -0.90 | -0.30 | -0.70 |
| Remorse | -0.65 | -0.10 | -0.50 |
| Disappointment | -0.70 | +0.10 | -0.30 |
| Embarrassment | -0.55 | +0.40 | -0.50 |
| Confusion | -0.20 | +0.30 | -0.40 |
| Curiosity | +0.30 | +0.40 | +0.20 |
| Realization | +0.10 | +0.30 | +0.20 |
| Disapproval | -0.40 | +0.30 | +0.30 |
| Surprise | +0.20 | +0.70 | -0.10 |
| Neutral | +0.00 | +0.00 | +0.00 |

---

## Multimodal Late Fusion Engine

**File:** `modules/fusion.py`

This is where the three independent sensory streams become one unified psychological state.

### Fusion Strategy: Weighted Late Fusion

```mermaid
graph TB
    subgraph Inputs
        T["Text Engine<br/>28 Scores + VAD"]
        A["Audio Engine<br/>28 Scores + VAD"]
        V["Video Engine<br/>28 Scores + VAD"]
    end

    subgraph Fusion["Weighted Late Fusion"]
        W["Apply Weights<br/>Text: 25% | Audio: 35% | Video: 40%"]
        S["Fuse 28-Emotion Scores<br/>score[e] = Σ(weight × modality_score[e])"]
        VAD["Fuse VAD Coordinates<br/>vad[dim] = Σ(weight × modality_vad[dim])"]
    end

    subgraph Analysis
        CD["Conflict Detector<br/>Cross-modality Valence<br/>comparison"]
        DT["Drift Tracker<br/>Rolling window of 6<br/>Valence + Arousal deltas"]
    end

    T -->|"25%"| W
    A -->|"35%"| W
    V -->|"40%"| W
    W --> S
    W --> VAD
    S --> CD
    VAD --> CD
    CD --> DT
    DT --> OUT["Unified Fingerprint"]
```

### Modality Weights

| Modality | Weight | Rationale |
|----------|--------|-----------|
| **Text** | 25% | Words can be deliberately curated; people mask with text |
| **Audio** | 35% | Vocal tone is harder to consciously control |
| **Video** | 40% | Facial micro-expressions are the hardest signal to fake |

> **Dynamic renormalization:** If a modality is missing (e.g., webcam off), the remaining weights are automatically renormalized to sum to 1.0. Text-only mode works with 100% text weight.

### Sarcasm & Conflict Detection

The engine cross-references the **Valence** axis across modalities:

```mermaid
graph LR
    subgraph Conflict Example
        TXT["Text Valence: +0.80<br/>'I'm having a wonderful day!'"]
        AUD["Audio Valence: -0.60<br/>Flat, monotone, sighing"]
    end
    TXT --> GAP["Valence Gap: 1.40<br/>Threshold: 0.40"]
    AUD --> GAP
    GAP --> FLAG["⚠️ CONFLICT DETECTED<br/>sarcasm_detected = True"]
    FLAG --> OVERRIDE["Override companion tone:<br/>'User is likely masking<br/>underlying emotions'"]
```

**Detection rules:**
- If `text_valence > +0.2` AND `audio_valence < -0.2` → Conflict (text masking negativity)
- If `text_valence < -0.2` AND `audio_valence > +0.2` → Conflict (text exaggerating negativity)
- Same logic applies to text vs. video valence

### Emotional Drift Tracking

The `DriftTracker` maintains a **rolling window of the last 6 interactions**, comparing the oldest and newest VAD coordinates:

```mermaid
graph LR
    T1["Turn 1<br/>V: -0.60<br/>A: +0.20"] --> T2["Turn 2<br/>V: -0.45<br/>A: +0.15"]
    T2 --> T3["Turn 3<br/>V: -0.30<br/>A: +0.10"]
    T3 --> T4["Turn 4<br/>V: -0.15<br/>A: +0.05"]
    T4 --> T5["Turn 5<br/>V: +0.10<br/>A: -0.05"]
    T5 --> T6["Turn 6<br/>V: +0.25<br/>A: -0.10"]

    T1 -.->|"ΔV = +0.85"| T6
    T6 --> DRIFT["Drift: IMPROVING<br/>'User's mood is warming'"]
```

| Drift Type | Condition | Description |
|------------|-----------|-------------|
| `improving` | ΔValence > +0.3 | Mood is warming/improving |
| `declining` | ΔValence < -0.3 | Mood is cooling/declining |
| `activating` | ΔArousal > +0.3 | Energy is rising |
| `calming` | ΔArousal < -0.3 | Energy is lowering |
| `stable` | Both deltas within ±0.3 | Emotional state is steady |

---

## The Companion Engine

**File:** `modules/companion.py`  
**Model:** Anthropic's **Claude Opus 4.5** via API

### Architecture

```mermaid
graph TB
    subgraph Input Assembly
        SYS["System Base Prompt<br/>Identity, rules, calibration"]
        EMO["Emotional Context Block<br/>Dominant, blend, VAD, tone"]
        CON["Conflict Alert Block<br/>(if sarcasm detected)"]
        DRI["Drift Report Block<br/>(if emotional shift detected)"]
    end

    subgraph Claude
        SP["Assembled System Prompt"]
        HIST["Last 10 conversation turns"]
        MSG["Current user message"]
        GEN["Claude Opus 4.5<br/>max_tokens: 300"]
    end

    SYS --> SP
    EMO --> SP
    CON --> SP
    DRI --> SP
    SP --> GEN
    HIST --> GEN
    MSG --> GEN
    GEN --> OUT["2-4 sentence emotionally<br/>calibrated response"]
```

### Identity Design Philosophy

The companion is **not** an assistant, chatbot, or therapist. It is a *presence*:

| Principle | Implementation |
|-----------|---------------|
| **No solving** | Never offers unsolicited advice or solutions |
| **No performing** | Never uses hollow affirmations or therapy-speak |
| **Emotional truth** | Always trusts the fingerprint over the literal words |
| **Energy matching** | Matches arousal: punchy when they're activated, soft when they're withdrawn |
| **Quiet > noise** | Two words can land harder than two paragraphs |

### Arousal-Based Response Calibration

| Arousal Level | Range | Response Style |
|---------------|-------|---------------|
| **High** | > +0.4 | Short, immediate, present tense. Ground first. |
| **Moderate** | -0.3 to +0.4 | Normal conversational flow. Warm, exploratory. |
| **Low** | < -0.3 | Slower, softer. Let silence breathe. One gentle observation. |

### 28 Companion Tone Instructions

Every dominant emotion maps to a specific behavioral instruction injected into Claude's system prompt:

| Emotion | Companion Instruction |
|---------|----------------------|
| Joy | Match energy. Be expansive and playful. |
| Excitement | Amplify enthusiasm. Explore big ideas together. |
| Amusement | Be witty. Lean into humor. Keep it light. |
| Pride | Celebrate deeply. Affirm the achievement. |
| Gratitude | Warm acknowledgment. Reflect shared meaning. |
| Relief | Let the calm settle. Quiet validation. No rush. |
| Optimism | Nurture forward momentum. Stay hopeful. |
| Admiration | Deepen the appreciation. Explore what they see. |
| Caring | Gentle, nurturing, other-focused presence. |
| Love | Warm, attentive, deeply present and unhurried. |
| Approval | Affirm and validate choices and perspective. |
| Desire | Acknowledge openly. Explore the want together. |
| Anger | Stay calm. De-escalate. Never challenge or argue. |
| Disgust | Validate without amplifying. Redirect gently. |
| Fear | Ground and stabilize. Small safe steps. No pressure. |
| Nervousness | Slow down. Reduce overwhelm. Steady companionship. |
| Annoyance | Acknowledge the friction. Do not add to it. |
| Sadness | Sit with them. No fixing. Just witness and stay. |
| Grief | Silent companionship. Zero positivity pressure. |
| Remorse | Non-judgmental. Reframe gently without dismissing. |
| Disappointment | Name the gap gently. Move forward slowly. |
| Embarrassment | Normalize. Reduce isolation. Light touch. |
| Confusion | Simplify. Clarify. One question at a time. |
| Curiosity | Go deep. Explore ideas. Be intellectually engaged. |
| Realization | Let the insight breathe. Build on it slowly. |
| Disapproval | Hear the concern. Engage constructively. |
| Surprise | Match the reaction first. Then process together. |
| Neutral | Open and curious. No emotional assumptions yet. |

---

## Real-Time WebSocket Pipeline

**File:** `backend.py`

The backend runs on **FastAPI** with a single WebSocket endpoint (`/ws`) that maintains a persistent, stateful connection with each client.

### Per-Message Processing

```python
# 1. Receive JSON payload from frontend
data = json.loads(await ws.receive_text())
user_text  = data["text"]      # Always present
audio_b64  = data["audio"]     # Optional: Base64 WAV from mic recording
frame_b64  = data["frame"]     # Optional: Base64 JPEG from webcam capture

# 2. Run all three modalities
text_result  = text_predict(user_text)
audio_result = predict_from_array(decoded_wav_array)
video_result = predict_from_frame(decoded_jpeg_frame)

# 3. Fuse into unified fingerprint
fingerprint = fuse(text_result, audio_result, video_result)

# 4. Track emotional drift across turns
drift = tracker.add(fingerprint)

# 5. Generate emotionally calibrated response
reply = generate_response(user_text, fingerprint, history, conflict, drift)

# 6. Send back to frontend
await ws.send_text(json.dumps({
    "reply": reply,
    "dominant": fingerprint["dominant"],
    "top5": fingerprint["top5"],
    "vad": fingerprint["vad"],
    "conflict": conflict,
    "drift": drift
}))
```

---

## Frontend Interface

**File:** `static/index.html`

A dark-themed, two-panel interface built with vanilla HTML/CSS/JS:

| Component | Description |
|-----------|-------------|
| **Left Panel** | Real-time perception dashboard — webcam feed, VAD bars, emotion blend chart, conflict/drift alerts, companion mode indicator |
| **Right Panel** | Conversational chat interface with emotion-tagged responses |
| **Webcam** | Captures a JPEG frame on every message send (if enabled) |
| **Microphone** | Record voice clips via MediaRecorder API, sent as Base64 WebM |
| **VAD Bars** | Live-updating visual bars for Valence, Arousal, and Dominance |
| **Emotion Blend** | Top 5 fused emotions displayed as relative-strength bars |

---

## Project Structure

```
emotion-companion/
│
├── backend.py                    # FastAPI server + WebSocket handler
├── requirements.txt              # All Python dependencies
├── .env                          # ANTHROPIC_API_KEY
├── .gitignore                    # Excludes venv, data, weights, media
│
├── modules/
│   ├── text_emotion.py           # RoBERTa GoEmotions classifier
│   ├── audio_emotion.py          # wav2vec2 VAD regression + Euclidean mapping
│   ├── video_emotion.py          # FER + MTCNN face detection + 7→28 expansion
│   ├── fusion.py                 # Weighted late fusion + conflict + drift
│   └── companion.py              # Claude Opus 4.5 prompt engineering
│
├── static/
│   └── index.html                # Full frontend UI (single-page app)
│
├── training/
│   └── download_cremd.py         # CREMA-D dataset downloader for fine-tuning
│
└── venv/                         # Python virtual environment
```

---

## Environment & Setup

### Hardware Requirements
- **GPU:** NVIDIA GPU with CUDA 12.1 support (developed on RTX 4060 Laptop)
- **VRAM:** Minimum 6GB (models load ~3.5GB combined)
- **RAM:** 16GB recommended

### Installation

```bash
# 1. Create & activate virtual environment
python -m venv venv
.\venv\Scripts\activate   # Windows

# 2. Install PyTorch with CUDA 12.1
pip install torch==2.2.2+cu121 torchvision==0.17.2+cu121 torchaudio==2.2.2+cu121 --index-url https://download.pytorch.org/whl/cu121

# 3. Install all other dependencies
pip install -r requirements.txt

# 4. Set your Anthropic API key
echo ANTHROPIC_API_KEY=sk-ant-... > .env
```

### Running

```bash
python -m uvicorn backend:app --host 127.0.0.1 --port 8000 --reload
```

Navigate to **http://127.0.0.1:8000** to interact with the Emotion Companion.

---

## Technical Challenges Overcome

| Challenge | Problem | Solution |
|-----------|---------|----------|
| **PyTorch Security Block** | 2025 `torch.load` vulnerability blocks `.bin` weight files | Migrated all models to `safetensors` format |
| **Custom Regression Head** | HuggingFace `AutoModel` strips audeering's classifier layers | Reverse-engineered safetensors and built custom `nn.Module` wrapper |
| **Double-Load Memory Leak** | Base model loaded twice into GPU (2×2GB) on import | Refactored to lazy-load weights only on first `predict()` call |
| **Categorical vs. Continuous** | Audio model outputs continuous VAD, not discrete labels | Built Euclidean distance mapping in 3D psychological space |
| **FER Neutral Bias** | Video model heavily defaults to "Neutral" | Applied p² contrast enhancement before expansion |
| **MTCNN Integration** | Default Haar Cascade fails in low light / off-angle | Replaced with deep learning MTCNN detector via `fer(mtcnn=True)` |
| **File Locking on Windows** | `WinError 5` / `WinError 32` during pip operations | Killed background Python processes, rebuilt venv from scratch |
| **PyTorch Hash Mismatch** | 2.4GB download corrupted repeatedly | Purged pip cache, forced single-version targeted downloads |

---

<div align="center">

*Built with obsessive attention to the space between words and feelings.*

</div>
