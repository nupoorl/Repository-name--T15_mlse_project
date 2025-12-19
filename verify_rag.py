from rag_engine import RAGEngine
import faiss

def verify_rag():
    print("Initializing RAG Engine...")
    rag = RAGEngine(use_gpu=False)
    
    # Force load indices
    rag.create_indices()
    
    print(f"Movie Text Index Size: {rag.movie_text_index.ntotal}")
    
    query = "A story about a space war"
    print(f"\nQuerying: '{query}'")
    
    # Manually search to see indices
    q_vec = rag.text_model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_vec)
    D, I = rag.movie_text_index.search(q_vec, k=3)
    
    print("Indices found:", I)
    
    # Try retrieval logic using dataframe
    print("\nRetrieving Metadata:")
    for idx_list in I:
        for idx in idx_list:
            if idx != -1:
                try:
                    movie = rag.movies_df.iloc[idx]
                    print(f"ID: {idx} | Title: {movie['title']} | Genre: {movie['genre']}")
                except IndexError:
                    print(f"ID: {idx} | Out of bounds for DataFrame size {len(rag.movies_df)}")

if __name__ == "__main__":
    verify_rag()
