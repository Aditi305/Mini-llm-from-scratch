from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

MODEL_PATH = "saved/gpt2_finetuned"

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)

# Fix padding issue
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

model.eval()

print("ChatGPT-like bot (type 'exit' to quit)")

while True:
    prompt = input("You: ")
    if prompt.lower() == "exit":
        break

    inputs = tokenizer(prompt, return_tensors="pt", padding=True)

    output = model.generate(
        **inputs,
        max_length=60,
        do_sample=True,
        temperature=0.7
    )

    print("Bot:", tokenizer.decode(output[0], skip_special_tokens=True))
