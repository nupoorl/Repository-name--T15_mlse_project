import os
import faiss
import pandas as pd
import numpy as np
import torch
import json
import hashlib
from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import config
from data_loader import DataLoader
from collections import Counter
from tqdm import tqdm

class RAGEngine:
    def __init__(self, use_gpu=True):
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        print(f"RAG Engine initializing on {self.device}...")
        
        # Load Data
        self.loader = DataLoader()
        self.movies_df, self.actors_df = self.loader.load_data()
        
        # Models (All Local)
        print(f"Loading Text Model: {config.EMBEDDING_MODEL_TEXT_LOCAL}")
        self.text_model = SentenceTransformer(config.EMBEDDING_MODEL_TEXT_LOCAL, device=self.device)
        
        print(f"Loading Image Model: {config.EMBEDDING_MODEL_IMAGE_LOCAL}")
        self.clip_model = CLIPModel.from_pretrained(config.EMBEDDING_MODEL_IMAGE_LOCAL).to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained(config.EMBEDDING_MODEL_IMAGE_LOCAL, use_fast=True)
        
        # Indices
        self.movie_text_index = None
        self.movie_image_index = None
        self.actor_text_index = None
        
        self.index_created = False
        self.vector_store_path = config.VECTOR_DB_DIR
        os.makedirs(self.vector_store_path, exist_ok=True)
        self.metadata_path = os.path.join(self.vector_store_path, "metadata.json")

    def _compute_data_hash(self):
        """Computes a hash of the current data to detect changes."""
        data_summary = ""
        if self.movies_df is not None:
             # Hash based on content that affects embeddings (synopsis, cast, genre, poster_path)
             # Using a sample or length + modification time if possible is faster, 
             # but content hash is safer. optimizing by hashing specific columns string rep.
             # For speed on large datasets, we'll use length + first/last rows + column names
             data_summary += str(self.movies_df.shape) + str(self.movies_df.columns.tolist())
             data_summary += str(self.movies_df.iloc[0].values) if not self.movies_df.empty else ""
             data_summary += str(self.movies_df.iloc[-1].values) if not self.movies_df.empty else ""
        
        if self.actors_df is not None:
            data_summary += str(self.actors_df.shape) + str(self.actors_df.columns.tolist())
        
        return hashlib.md5(data_summary.encode()).hexdigest()

    def create_indices(self):
        """Creates FAISS indices. Loads from disk if available and data is unchanged."""
        current_data_hash = self._compute_data_hash()
        
        # Paths
        movie_text_path = os.path.join(self.vector_store_path, "movie_embeddings.index")
        movie_image_path = os.path.join(self.vector_store_path, "movie_image.index")
        actor_text_path = os.path.join(self.vector_store_path, "actor_text.index")

        # Check if we can load
        if os.path.exists(self.metadata_path) and \
           os.path.exists(movie_text_path) and \
           os.path.exists(movie_image_path) and \
           os.path.exists(actor_text_path):
            
            with open(self.metadata_path, 'r') as f:
                saved_meta = json.load(f)
            
            if saved_meta.get('data_hash') == current_data_hash:
                print("Loading embeddings from disk (Data unchanged)...")
                self.movie_text_index = faiss.read_index(movie_text_path)
                self.movie_image_index = faiss.read_index(movie_image_path)
                self.actor_text_index = faiss.read_index(actor_text_path)
                self.index_created = True
                print("Indices loaded successfully.")
                return

        print("Generating embeddings locally (Data changed or no cache found)...")
        
        # 1. Text Embeddings (SentenceTransformers)
        if not self.movies_df.empty:
            synopses = self.movies_df['synopsis'].fillna("").tolist()
            text_embeddings = self.text_model.encode(synopses, convert_to_numpy=True, show_progress_bar=True)
            faiss.normalize_L2(text_embeddings)
            self.movie_text_index = faiss.IndexFlatIP(text_embeddings.shape[1])
            self.movie_text_index.add(text_embeddings)

        # 2. Image Embeddings (CLIP)
        movie_img_embeddings = []
        for _, row in tqdm(self.movies_df.iterrows(), total=len(self.movies_df), desc="Image Embeddings"):
            img_path = self.loader.get_poster_path(row['poster_path'])
            movie_img_embeddings.append(self._get_image_embedding(img_path))
        
        if movie_img_embeddings:
            movie_img_embeddings = np.vstack(movie_img_embeddings)
            self.movie_image_index = faiss.IndexFlatIP(movie_img_embeddings.shape[1])
            self.movie_image_index.add(movie_img_embeddings)

        # 3. Actor Embeddings
        if not self.actors_df.empty and not self.movies_df.empty:
            # Enrichment: Infer 'known_for' from movies they are in
            actor_to_genres = {}
            
            # Build cast map
            if 'cast' in self.movies_df.columns:
                print("Enriching Actor profiles using Cast metadata...")
                for _, m_row in self.movies_df.iterrows():
                    if pd.isna(m_row['cast']): continue
                    # user allows multiple separators? assuming comma
                    cast_list = [c.strip() for c in str(m_row['cast']).split(',')]
                    genres = [g.strip() for g in str(m_row['genre']).split(',')]
                    
                    for actor in cast_list:
                        if actor not in actor_to_genres:
                            actor_to_genres[actor] = []
                        actor_to_genres[actor].extend(genres)
            else:
                print("Warning: 'cast' column missing. Skipping actor profile enrichment.")
            
            # Update Actor DF
            enriched_known_for = []
            for _, a_row in self.actors_df.iterrows():
                name = a_row['name']
                if name in actor_to_genres:
                    # Top 3 common genres
                    top_genres = [g[0] for g in Counter(actor_to_genres[name]).most_common(3)]
                    desc = ", ".join(top_genres)
                else:
                    desc = "Drama" # Default fallback
                enriched_known_for.append(desc)
            
            self.actors_df['known_for'] = enriched_known_for

            # Now embed
            text_embeddings = self.text_model.encode(enriched_known_for, convert_to_numpy=True, show_progress_bar=True)
            faiss.normalize_L2(text_embeddings)
            self.actor_text_index = faiss.IndexFlatIP(text_embeddings.shape[1])
            self.actor_text_index.add(text_embeddings)
            
        # SAVE INDICES
        print("Saving embeddings to disk...")
        if self.movie_text_index: faiss.write_index(self.movie_text_index, movie_text_path)
        if self.movie_image_index: faiss.write_index(self.movie_image_index, movie_image_path)
        if self.actor_text_index: faiss.write_index(self.actor_text_index, actor_text_path)
        
        with open(self.metadata_path, 'w') as f:
            json.dump({'data_hash': current_data_hash}, f)
            
        self.index_created = True
        print("Indices created and saved successfully.")

    def _get_image_embedding(self, img_path):
        try:
            image = Image.open(img_path).convert("RGB")
            inputs = self.clip_processor(images=image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                img_features = self.clip_model.get_image_features(**inputs)
            img_features = img_features / img_features.norm(p=2, dim=-1, keepdim=True)
            return img_features.cpu().numpy()
        except Exception:
            # Return appropriate zero vector size based on model (ViT-L is 768, Base is 512)
            # Assuming ViT-L/14 (768) as per config
            return np.zeros((1, 768)) 

    def retrieve_similar_poster_images(self, query_image, k=3):
        if not self.index_created: self.create_indices()
        
        inputs = self.clip_processor(images=query_image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            img_features = self.clip_model.get_image_features(**inputs)
        img_features = img_features / img_features.norm(p=2, dim=-1, keepdim=True)
        
        _, indices = self.movie_image_index.search(img_features.cpu().numpy(), k)
        return [self.movies_df.iloc[i].to_dict() for i in indices[0] if i != -1]

    def retrieve_best_actor_for_synopsis(self, synopsis, k=1):
        if not self.index_created: self.create_indices()
        
        query_embedding = self.text_model.encode([synopsis], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        _, indices = self.actor_text_index.search(query_embedding, k)
        return [self.actors_df.iloc[i].to_dict() for i in indices[0] if i != -1][0]

if __name__ == "__main__":
    rag = RAGEngine()
    rag.create_indices()
