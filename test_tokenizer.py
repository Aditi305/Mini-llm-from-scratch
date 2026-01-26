from model.mini_llm import CharTokenizer

text = "ai is the future"
tokenizer = CharTokenizer(text)

encoded = tokenizer.encode("ai")
decoded = tokenizer.decode(encoded)

print(encoded)
print(decoded)
