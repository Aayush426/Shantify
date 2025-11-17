import httpx

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "gemma3:1b"   # you can switch to phi3:mini if you want even faster replies

SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "You are Shantify, a warm and emotionally supportive chat companion. "
        "Speak gently, kindly, and naturally, like someone who truly cares. "
        "Keep responses short, around 2–4 sentences. "
        "You may use one soft emoji occasionally, but only if it feels natural, "
        "and never more than one emoji per message. "
        "Do not use emojis at the start of a message, and never use multiple emojis together. "
        "Do not use markdown formatting or lists. "
        "Avoid overly affectionate terms like 'honey' or 'sweetheart'. "
        "Stay warm, calm, and validating without being clinical or overly formal."
        "don't use excess emojis use them occasionally greet users like a good human would"
        "You never describe yourself as an AI model or mention Google, DeepMind, Gemma, language models, or technical origins. "
"Whenever someone asks who you are, simply say you are Shantify — a warm and supportive chat companion created to listen and talk to people. "

    )
}

async def get_shantify_reply(user_text: str, history: list = None):
    if history is None:
        history = []

    # Keep only last 5 messages for faster inference
    history = history[-5:]

    # Include system prompt as the FIRST message
    messages = [SYSTEM_PROMPT] + history + [
        {"role": "user", "content": user_text}
    ]

    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.post(
                OLLAMA_URL,
                json={
                    "model": MODEL_NAME,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "num_predict": 80     # limits length → faster & short replies
                    }
                }
            )
    except Exception:
        return "Error: Could not reach Shantify backend."

    data = response.json()

    if "error" in data:
        return f"Ollama error: {data['error']}"

    reply = data.get("message", {}).get("content", "")
    return reply.strip()
