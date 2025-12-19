import json
import os
from rag_engine import RAGEngine
import config

def fix_metadata_hash():
    print("Initializing RAG Engine to compute current data hash...")
    # Initialize without creating indices to avoid triggering the logic yet
    rag = RAGEngine(use_gpu=False) 
    
    current_hash = rag._compute_data_hash()
    print(f"Current Data Hash (computed from CSV/Actors): {current_hash}")
    
    metadata_path = os.path.join(config.VECTOR_DB_DIR, "metadata.json")
    
    if os.path.exists(metadata_path):
        with open(metadata_path, 'r') as f:
            saved_data = json.load(f)
            saved_hash = saved_data.get('data_hash')
            print(f"Saved Metadata Hash: {saved_hash}")
            
        if saved_hash != current_hash:
            print("Hash mismatch! Updating metadata.json to prevent overwrite of new index...")
            with open(metadata_path, 'w') as f:
                json.dump({'data_hash': current_hash}, f)
            print("Updated metadata.json with current hash.")
        else:
            print("Hash matches. No update needed.")
    else:
        print("metadata.json not found. Creating it...")
        with open(metadata_path, 'w') as f:
            json.dump({'data_hash': current_hash}, f)
        print("Created metadata.json.")

if __name__ == "__main__":
    fix_metadata_hash()
