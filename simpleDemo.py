"""
Minimal Transformer Framework
-----------------------------
A small educational GPT-style Transformer implemented in PyTorch.

It includes:
1. Character tokenizer
2. Token embedding
3. Positional embedding
4. Masked multi-head self-attention
5. Feed-forward network
6. Transformer block
7. Mini GPT model
8. Training loop
9. Text generation

This is not a production framework. It is designed to expose the internal logic clearly.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Character-Level Tokenizer
# ============================================================

class CharTokenizer:
    def __init__(self, text: str):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(chars)

    def encode(self, text: str):
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        return "".join([self.itos[i] for i in ids])


# ============================================================
# 2. Single Attention Head
# ============================================================

class SelfAttentionHead(nn.Module):
    def __init__(self, embed_dim: int, head_dim: int, block_size: int, dropout: float):
        super().__init__()

        self.key = nn.Linear(embed_dim, head_dim, bias=False)
        self.query = nn.Linear(embed_dim, head_dim, bias=False)
        self.value = nn.Linear(embed_dim, head_dim, bias=False)

        # Lower-triangular mask for autoregressive attention.
        # Token at position t can only attend to positions <= t.
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)
        self.head_dim = head_dim

    def forward(self, x):
        """
        x shape: [B, T, C]
        B = batch size
        T = sequence length
        C = embedding dimension
        """
        B, T, C = x.shape

        k = self.key(x)    # [B, T, head_dim]
        q = self.query(x)  # [B, T, head_dim]
        v = self.value(x)  # [B, T, head_dim]

        # Attention score matrix: [B, T, T]
        # Each token compares its query with all token keys.
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        # Apply causal mask.
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # Convert scores into attention weights.
        att = F.softmax(scores, dim=-1)
        att = self.dropout(att)

        # Weighted sum of values.
        out = att @ v  # [B, T, head_dim]
        return out


# ============================================================
# 3. Multi-Head Attention
# ============================================================

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, block_size: int, dropout: float):
        super().__init__()
        assert embed_dim % num_heads == 0

        head_dim = embed_dim // num_heads
        self.heads = nn.ModuleList([
            SelfAttentionHead(embed_dim, head_dim, block_size, dropout)
            for _ in range(num_heads)
        ])

        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Concatenate all attention heads along the channel dimension.
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out


# ============================================================
# 4. Feed Forward Network
# ============================================================

class FeedForward(nn.Module):
    def __init__(self, embed_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.ReLU(),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# 5. Transformer Block
# ============================================================

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, block_size: int, dropout: float):
        super().__init__()

        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, block_size, dropout)

        self.ln2 = nn.LayerNorm(embed_dim)
        self.ffwd = FeedForward(embed_dim, dropout)

    def forward(self, x):
        # Pre-norm Transformer style:
        # normalize first, then apply sublayer, then residual add.
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


# ============================================================
# 6. Mini GPT Model
# ============================================================

class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int = 64,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)

        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, block_size, dropout)
            for _ in range(num_layers)
        ])

        self.ln_final = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, idx, targets=None):
        """
        idx shape: [B, T]
        targets shape: [B, T]
        """
        B, T = idx.shape
        assert T <= self.block_size

        token_emb = self.token_embedding(idx)  # [B, T, C]

        positions = torch.arange(T, device=idx.device)
        pos_emb = self.position_embedding(positions)  # [T, C]

        x = token_emb + pos_emb  # [B, T, C]
        x = self.blocks(x)
        x = self.ln_final(x)

        logits = self.lm_head(x)  # [B, T, vocab_size]

        loss = None
        if targets is not None:
            B, T, V = logits.shape
            logits_flat = logits.view(B * T, V)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        """
        Autoregressive generation.
        idx shape: [B, T]
        """
        for _ in range(max_new_tokens):
            # Keep only the last block_size tokens.
            idx_cond = idx[:, -self.block_size:]

            logits, _ = self(idx_cond)

            # Use logits from last time step only.
            logits = logits[:, -1, :]  # [B, vocab_size]
            probs = F.softmax(logits, dim=-1)

            # Sample next token.
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to sequence.
            idx = torch.cat([idx, idx_next], dim=1)

        return idx


# ============================================================
# 7. Data Batching
# ============================================================

def get_batch(data, batch_size: int, block_size: int, device: str):
    """
    Create random training examples.

    x: characters from position t to t+block_size-1
    y: next characters from t+1 to t+block_size
    """
    ix = torch.randint(len(data) - block_size, (batch_size,))

    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])

    return x.to(device), y.to(device)


# ============================================================
# 8. Training Script
# ============================================================

def train_demo():
    # A tiny training corpus.
    text = """
    transformer models learn by predicting the next token.
    attention lets each token look at previous tokens.
    gradients update the weights through backpropagation.
    """

    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    block_size = 32
    batch_size = 16

    model = MiniGPT(
        vocab_size=tokenizer.vocab_size,
        block_size=block_size,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    max_steps = 1000

    for step in range(max_steps):
        xb, yb = get_batch(data, batch_size, block_size, device)

        logits, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"step {step}, loss {loss.item():.4f}")

    # Generate text.
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(start, max_new_tokens=300)[0].tolist()
    print("\nGenerated text:\n")
    print(tokenizer.decode(generated))


if __name__ == "__main__":
    train_demo()
