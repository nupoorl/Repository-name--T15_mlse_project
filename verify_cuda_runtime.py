import torch
from models import PosterGenerator
from rag_engine import RAGEngine

print("-" * 30)
print("RUNTIME DEVICE CHECK")
print("-" * 30)

if not torch.cuda.is_available():
    print("CRITICAL: CUDA NOT DETECTED by PyTorch!")
    exit(1)

print(f"CUDA Device: {torch.cuda.get_device_name(0)}")

print("\nChecking RAGEngine (Embeddings)...")
try:
    rag = RAGEngine(use_gpu=True)
    print(f"RAG Text Model Device: {rag.text_model.device}")
    print(f"RAG CLIP Model Device: {rag.clip_model.device}")
except Exception as e:
    print(f"RAG Init Failed: {e}")

print("\nChecking PosterGenerator (SDXL)...")
try:
    pg = PosterGenerator(use_gpu=True)
    print(f"SDXL Pipeline Device: {pg.pipe.device}")
except Exception as e:
    print(f"PosterGen Init Failed: {e}")

print("-" * 30)
