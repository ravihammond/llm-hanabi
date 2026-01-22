import os
import time

import torch
import transformers
import sentence_transformers
from sentence_transformers import SentenceTransformer


def main():
    # Point this at the folder you downloaded via snapshot_download (volume-mounted into the container)
    model_dir = os.environ.get("EMBEDDINGGEMMA_DIR", "embeddinggemma")

    print("=== Versions ===")
    print("torch:", torch.__version__)
    print("transformers:", transformers.__version__)
    print("sentence-transformers:", sentence_transformers.__version__)
    print()

    print("=== CUDA ===")
    print("torch.cuda.is_available():", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("cuda device count:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"  [{i}] {torch.cuda.get_device_name(i)}")
    print()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32  # EmbeddingGemma note: avoid float16; use float32/bfloat16 in practice.

    print(f"=== Loading model from local dir: {model_dir} ===")
    t0 = time.time()
    model = SentenceTransformer(
        model_dir,
        device=device,
        model_kwargs={"torch_dtype": dtype},
    )
    print(f"Loaded in {time.time() - t0:.2f}s on device={device} dtype={dtype}")
    print()

    # Basic embedding test
    text = "hello world"
    v = model.encode(text, normalize_embeddings=True)
    print("=== Encode test ===")
    print("text:", text)
    print("embedding shape:", getattr(v, "shape", None))
    print("first 8 dims:", v[:8])
    # quick norm check (should be ~1.0 if normalize_embeddings=True)
    norm = float((v * v).sum() ** 0.5)
    print("L2 norm:", norm)
    print()

    # Retrieval-style test (query vs docs + similarity)
    query = "Which planet is known as the Red Planet?"
    docs = [
        "Venus is often called Earth's twin because of its similar size and proximity.",
        "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
        "Jupiter, the largest planet in our solar system, has a prominent red spot.",
        "Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
    ]

    print("=== Retrieval-style similarity test ===")
    q_emb = model.encode_query(query, normalize_embeddings=True)
    d_emb = model.encode_document(docs, normalize_embeddings=True)
    sims = model.similarity(q_emb, d_emb)

    print("query:", query)
    print("doc embeddings shape:", d_emb.shape)
    print("similarities:", sims)

    # best match
    best_idx = int(torch.argmax(sims).item()) if hasattr(torch, "argmax") else int(sims.argmax())
    print("best doc idx:", best_idx)
    print("best doc:", docs[best_idx])


if __name__ == "__main__":
    main()
