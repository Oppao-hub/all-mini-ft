# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer

# 1. Check if M1 acceleration is available
if torch.backends.mps.is_available():
    device = "mps"
    print("🚀 Success! Using Apple Silicon M1 (MPS) acceleration.")
else:
    device = "cpu"
    print("⚠️ M1 acceleration not found. Falling back to CPU.")

# 2. Load MiniLM onto the M1 chip
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device=device)

# 3. Test a quick embedding
text = "The MacBook Air M1 handles embeddings efficiently."
embedding = model.encode(text)

print(f"Embedding generated successfully! Vector size: {len(embedding)}")
