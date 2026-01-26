import torch
from model.gpt2 import load_model

model, tokenizer = load_model()

text = "AI will change the world."
inputs = tokenizer(text, return_tensors="pt")

optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

model.train()
for epoch in range(5):
    outputs = model(**inputs, labels=inputs["input_ids"])
    loss = outputs.loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    print(f"Epoch {epoch+1} | Loss: {loss.item()}")

model.save_pretrained("saved/gpt2_finetuned")
tokenizer.save_pretrained("saved/gpt2_finetuned")
