def CharTokenTest(text: str):
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    vocab_size = len(chars)

if  __name__ == "__main__":
    text = "Hello, generative ai"
    CharTokenTest(text)
