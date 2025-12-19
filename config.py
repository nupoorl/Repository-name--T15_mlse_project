import os

# Configuration for the Movie Poster RAG Project

# Paths
DATASET_ROOT_DIR = None # Not used directly if absolute paths are set below

# Absolute Paths (User Configured)
MOVIES_CSV_PATH = r"C:\Users\DAIICT A\Documents\MLSE_ext\mpst_filtered.csv"
POSTERS_DIR_PATH = r"C:\Users\DAIICT A\Documents\MLSE_ext\posters"
ACTORS_DIR_PATH = r"C:\Users\DAIICT A\Documents\MLSE_ext\Actors"

# Deprecated relative paths (keeping just in case, but unused)
METADATA_FILE_NAME = "movies.csv"
IMAGES_DIR_NAME = "posters"

# API Keys
# Get key from: https://aistudio.google.com/app/apikey
GEMINI_API_KEY = "AIzaSyDER1T91429bLqn-7wdcxnwdKsDwbfgS5Y"

# RAG Settings
TOP_K_RETRIEVAL = 3

# Models
# Embedding: Local for both (Free & Fast)
EMBEDDING_MODEL_TEXT_LOCAL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_IMAGE_LOCAL = "openai/clip-vit-large-patch14" 

# Generation
T2I_MODEL_LOCAL = "stabilityai/stable-diffusion-xl-base-1.0"
# Fallback if SDXL is too heavy: "runwayml/stable-diffusion-v1-5"

GEMINI_MODEL = "models/gemini-2.0-flash"

# Vector DB Paths
VECTOR_DB_DIR = "vector_store"