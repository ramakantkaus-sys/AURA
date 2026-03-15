import asyncio
import base64
import json
import os
import sys
import tempfile
import traceback

import numpy as np
import soundfile as sf
import cv2
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.dirname(__file__))

from modules.text_emotion  import predict as text_predict
from modules.audio_emotion import predict_from_array
from modules.video_emotion import predict_from_frame
from modules.fusion        import fuse, DriftTracker
from modules.companion     import generate_response

app = FastAPI()

# Serve frontend from /static
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    tracker = DriftTracker(window=6)
    history = []
    print("[backend] Client connected.")

    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)

            user_text  = data.get("text", "").strip()
            audio_b64  = data.get("audio")   # base64 WAV
            frame_b64  = data.get("frame")   # base64 JPEG

            if not user_text:
                continue

            # ── Run all three modalities ──────────────────────
            text_result  = None
            audio_result = None
            video_result = None

            # Text — always present
            try:
                text_result = text_predict(user_text)
            except Exception as e:
                print(f"[text] Error: {e}")

            # Audio — if provided
            if audio_b64:
                try:
                    audio_bytes = base64.b64decode(audio_b64)
                    with tempfile.NamedTemporaryFile(
                        suffix=".wav", delete=False
                    ) as f:
                        f.write(audio_bytes)
                        tmp_path = f.name
                    audio_arr, _ = sf.read(tmp_path)
                    os.unlink(tmp_path)
                    if audio_arr.ndim > 1:
                        audio_arr = audio_arr.mean(axis=1)
                    audio_arr = audio_arr.astype(np.float32)
                    audio_result = predict_from_array(audio_arr)
                except Exception as e:
                    print(f"[audio] Error: {e}")

            # Video — if provided
            if frame_b64:
                try:
                    frame_bytes = base64.b64decode(frame_b64)
                    frame_arr   = np.frombuffer(frame_bytes, np.uint8)
                    frame       = cv2.imdecode(frame_arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        video_result = predict_from_frame(frame)
                except Exception as e:
                    print(f"[video] Error: {e}")

            # ── Fuse ──────────────────────────────────────────
            try:
                fingerprint = fuse(
                    text_result=text_result,
                    audio_result=audio_result,
                    video_result=video_result,
                )
            except Exception as e:
                print(f"[fusion] Error: {e}")
                traceback.print_exc()
                continue

            drift    = tracker.add(fingerprint)
            conflict = fingerprint.get("conflict")

            # ── Generate response ─────────────────────────────
            try:
                reply = generate_response(
                    user_text=user_text,
                    fingerprint=fingerprint,
                    conversation_history=history,
                    conflict=conflict,
                    drift=drift,
                )
            except Exception as e:
                print(f"[companion] Error: {e}")
                reply = "Something went wrong generating a response."

            # Update conversation history
            history.append({"role": "user",      "content": user_text})
            history.append({"role": "assistant",  "content": reply})

            # ── Send back to frontend ─────────────────────────
            payload = {
                "reply":      reply,
                "dominant":   fingerprint["dominant"],
                "top5":       fingerprint["top5"],
                "vad":        fingerprint["vad"],
                "tone":       fingerprint["tone_guidance"],
                "conflict":   conflict,
                "drift":      drift,
                "sources":    fingerprint.get("sources", {}),
                "weights":    fingerprint.get("active_weights", {}),
            }
            await ws.send_text(json.dumps(payload))

    except WebSocketDisconnect:
        print("[backend] Client disconnected.")
    except Exception as e:
        print(f"[backend] Unhandled error: {e}")
        traceback.print_exc()