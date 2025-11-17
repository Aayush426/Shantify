import torch
import torch_directml
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "microsoft/phi-3-mini-4k-instruct"

# Force DirectML device
device = torch_directml.device()
print("Using device:", device)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load model (float16)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16
)

# Move model to DirectML GPU
model.to(device)

def test_response(text, emotion):
    system_prompt = (
        "You are Shantify, an empathetic mental wellness companion. "
        "You respond with warmth, emotional intelligence, and kindness. "
        "You never give medical advice. "
        "You validate feelings and end with a gentle question."
    )

    prompt = f"""
<|system|>
{system_prompt}

<|user|>
Emotion detected: {emotion}
User said: "{text}"

<|assistant|>
"""

    # Tokenize and send to DirectML
    inputs = tokenizer(prompt, return_tensors="pt")
    for k in inputs:
        inputs[k] = inputs[k].to(device)

    # Generate
    output = model.generate(
        **inputs,
        max_length=200,
        repetition_penalty=1.2
    )

    reply = tokenizer.decode(output[0], skip_special_tokens=True)
    reply = reply.split("<|assistant|>")[-1].strip()

    return reply

print("\nGenerating test reply...\n")
result = test_response("I feel really tired and overwhelmed today.", "sad")
print("MODEL REPLY:\n", result)
