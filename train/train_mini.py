import torch
import torch.nn as nn
import torch.nn.functional as F
from model.mini_llm import CharTokenizer

# --------------------
# Config
# --------------------
block_size = 32
embed_size = 32
device = "cpu"

# --------------------
# Load data
# --------------------
with open("data/text.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = CharTokenizer(text)
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

vocab_size = tokenizer.vocab_size

# --------------------
# Batch function
# --------------------
def get_batch(data, block_size):
    ix = torch.randint(len(data) - block_size - 1, (1,))
    x = data[ix : ix + block_size]
    y = data[ix + 1 : ix + block_size + 1]
    return x.unsqueeze(0), y.unsqueeze(0)  # (B, T)

# --------------------
# Self-Attention
# --------------------
class SelfAttention(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        self.key = nn.Linear(embed_size, embed_size, bias=False)
        self.query = nn.Linear(embed_size, embed_size, bias=False)
        self.value = nn.Linear(embed_size, embed_size, bias=False)

    def forward(self, x):
        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) / (C ** 0.5)

        mask = torch.tril(torch.ones(T, T))
        wei = wei.masked_fill(mask == 0, float('-inf'))

        wei = F.softmax(wei, dim=-1)


        v = self.value(x)
        return wei @ v
    
class FeedForward(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.ReLU(),
            nn.Linear(4 * embed_size, embed_size)
        )

    def forward(self, x):
        return self.net(x)

# --------------------
# Transformer LM
# --------------------
class TransformerBlock(nn.Module):
    def __init__(self, embed_size):
        super().__init__()
        self.attn = SelfAttention(embed_size)
        self.ffwd = FeedForward(embed_size)
        self.ln1 = nn.LayerNorm(embed_size)
        self.ln2 = nn.LayerNorm(embed_size)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual + norm
        x = x + self.ffwd(self.ln2(x))   # residual + norm
        return x

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, embed_size):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_size)
        self.pos_embed = nn.Embedding(block_size, embed_size)
        self.blocks = TransformerBlock(embed_size)
        self.lm_head = nn.Linear(embed_size, vocab_size)

    def forward(self, idx):
        B, T = idx.shape

        tok_emb = self.token_embed(idx)
        pos_emb = self.pos_embed(torch.arange(T))
        x = tok_emb + pos_emb

        x = self.blocks(x)
        logits = self.lm_head(x)
        return logits

# --------------------
# Generate
# --------------------
@torch.no_grad()
def generate(model, start_char, max_len=200):
    model.eval()

    idx = torch.tensor([[tokenizer.stoi[start_char]]])

    for _ in range(max_len):
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)
        probs = F.softmax(logits[:, -1, :], dim=-1)

        next_idx = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_idx], dim=1)

    return tokenizer.decode(idx[0].tolist())

# --------------------
# Train
# --------------------
model = TransformerLM(vocab_size, embed_size)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

for step in range(20000):
    xb, yb = get_batch(data, block_size)
    logits = model(xb)

    loss = F.cross_entropy(
        logits.view(-1, vocab_size),
        yb.view(-1)
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

print("\n--- Generated Text ---\n")
print(generate(model, start_char="a"))
