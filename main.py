# main.py
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Depends
from pydantic import BaseModel
import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from sqlmodel import Session
from fastapi.middleware.cors import CORSMiddleware

from database import get_session, create_db
from models import ChatMessage
# Import the improved chat engine function (expects history: List[dict])
from chat_engine import get_shantify_reply

# ======================================
# CONFIG
# ======================================

MODEL_DIR = r"C:\Users\Aayush\OneDrive\Desktop\Shantify\ml-engine\model\shantify-emotion-model"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================================
# LOAD EMOTION MODEL (ON STARTUP)
# ======================================

try:
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    emotion_model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR)
    emotion_model.to(DEVICE)
    emotion_model.eval()
except Exception as e:
    # If you want the server to still run without the model, handle gracefully.
    # For now re-raise so you immediately see missing model problems.
    raise RuntimeError(f"Failed to load emotion model from {MODEL_DIR}: {e}")


# ======================================
# FASTAPI APP
# ======================================

app = FastAPI(
    title="Shantify Mental Wellness API",
    description="Emotion detection + Shantify wellness chatbot",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # frontend can call backend without issues
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

create_db()   # ensure DB exists


# ======================================
# REQUEST / RESPONSE MODELS
# ======================================

class TextRequest(BaseModel):
    text: str


class ChatRequest(BaseModel):
    text: str
    # Optional history coming from frontend, must be list of {"role": "...", "content": "..."}
    history: Optional[List[Dict[str, str]]] = None
    # optional param to override how many rows to fetch from DB if history absent
    history_rows: Optional[int] = 3


# ======================================
# EMOTION PREDICTION ENDPOINT
# ======================================

@app.post("/predict")
async def predict_emotion(req: TextRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=48
        )
        # move tensors to device correctly
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = emotion_model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)[0]

        pred_id = int(torch.argmax(probs))
        emotion = emotion_model.config.id2label[pred_id]

        return {
            "emotion": emotion,
            "confidence": float(probs[pred_id]),
            "probabilities": [float(x) for x in probs.tolist()]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Emotion model error: {e}")


# ======================================
# CHAT HISTORY (return structured messages list)
# ======================================

def get_chat_history(session: Session, limit: int = 3) -> List[Dict[str, str]]:
    """
    Returns the last `limit` ChatMessage rows as a list of role/content dicts
    in chronological order, e.g.
      [
        {"role":"user","content":"..."},
        {"role":"assistant","content":"..."},
        ...
      ]

    Note: each ChatMessage row contains user_text and bot_reply (assistant).
    """
    rows = (
        session.query(ChatMessage)
        .order_by(ChatMessage.id.desc())
        .limit(limit)
        .all()
    )
    # reverse to chronological
    rows.reverse()

    messages: List[Dict[str, str]] = []
    for r in rows:
        # if user_text exists, append it
        if getattr(r, "user_text", None):
            messages.append({"role": "user", "content": r.user_text})
        # if bot_reply exists, append it
        if getattr(r, "bot_reply", None):
            messages.append({"role": "assistant", "content": r.bot_reply})
    return messages


# ======================================
# MAIN CHAT ENDPOINT
# ======================================

@app.post("/chat")
async def chat(payload: ChatRequest, session: Session = Depends(get_session)):
    user_text = payload.text.strip()
    if not user_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    # --- 1. Emotion detection (we keep it locally, but DO NOT pass to Ollama) ---
    try:
        inputs = tokenizer(
            user_text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=48
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = emotion_model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]
        pred_id = int(torch.argmax(probs))
        emotion = emotion_model.config.id2label[pred_id]
        emotion_confidence = float(probs[pred_id])
    except Exception as e:
        # If emotion detection fails, still attempt to serve the chat but warn user
        raise HTTPException(status_code=500, detail=f"Emotion model inference failed: {e}")

    # --- 2. Assemble history for Ollama ---
    if payload.history:
        # Trust and use the provided structured history from the frontend
        # Validate minimal shape
        history = []
        for msg in payload.history:
            role = msg.get("role", "").strip()
            content = msg.get("content", "").strip()
            if role not in ("user", "assistant") or not content:
                # Skip invalid entries silently (or you can raise)
                continue
            history.append({"role": role, "content": content})
    else:
        # Build history from DB (last N rows)
        history_rows = payload.history_rows if payload.history_rows and payload.history_rows > 0 else 3
        history = get_chat_history(session, limit=history_rows)

    # Always include current user_text as the last 'user' message to send to Ollama
    # The chat engine will append the user message internally; here we pass the history
    # WITHOUT the current message and let get_shantify_reply add the current message.
    # However the get_shantify_reply signature we use will accept (user_text, history)
    try:
        bot_reply = await get_shantify_reply(user_text=user_text, history=history)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat engine error: {e}")

    # --- 4. Save to DB ---
    try:
        chat_entry = ChatMessage(
            user_text=user_text,
            bot_reply=bot_reply,
            emotion=emotion
        )
        session.add(chat_entry)
        session.commit()
        session.refresh(chat_entry)
    except Exception as e:
        # DB errors should not leak raw exceptions
        raise HTTPException(status_code=500, detail=f"Database error saving chat: {e}")

    return {
        "emotion": emotion,
        "emotion_confidence": emotion_confidence,
        "reply": bot_reply,
        "message_id": chat_entry.id
    }


# ======================================
# HEALTH CHECK
# ======================================

@app.get("/")
async def root():
    return {"message": "Shantify Backend running"}

@app.get("/ping")
async def ping():
    return {"status": "ok", "msg": "alive"}
