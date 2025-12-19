import faiss
import os
import config

vector_store_path = config.VECTOR_DB_DIR
movie_text_path = os.path.join(vector_store_path, "movie_text.index")
movie_embeddings_path = os.path.join(vector_store_path, "movie_embeddings.index")

def inspect_index(name, path):
    if os.path.exists(path):
        try:
            index = faiss.read_index(path)
            print(f"--- {name} ---")
            print(f"Path: {path}")
            print(f"ntotal: {index.ntotal}")
            print(f"d (dimension): {index.d}")
            print(f"Metric type: {index.metric_type}")
        except Exception as e:
            print(f"Error loading {name}: {e}")
    else:
        print(f"{name} not found at {path}")


inspect_index("Current Movie Text Index", movie_text_path)
inspect_index("New Movie Embeddings Index", movie_embeddings_path)
inspect_index("Current Actor Text Index", os.path.join(vector_store_path, "actor_text.index"))

