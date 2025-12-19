import gradio as gr
from rag_engine import RAGEngine
from models import PosterGenerator, SynopsisGenerator, CastingDirector
import numpy as np

# Initialize
print("Initializing Gemini + Local SDXL System...")
# Initialize RAG (Local Embeddings)
rag = RAGEngine(use_gpu=False)
rag.create_indices()

# Initialize Generators
# PosterGen will load SDXL model locally (heavy)
poster_gen = PosterGenerator(use_gpu=False) 
synopsis_gen = SynopsisGenerator()
casting_dir = CastingDirector()

def t2i_pipeline(synopsis):
    log = []
    
    # 1. Cast Actor (Local Vector Search)
    log.append("Finding actor (Local retrieval)...")
    best_actor = rag.retrieve_best_actor_for_synopsis(synopsis)
    log.append(f"Vector Match: {best_actor['name']}")
    
    # 2. Refine Title & Cast (Gemini Text)
    log.append("Generating Title & Casting (Gemini)...")
    cast_response = casting_dir.generate_title_and_cast_suggestion(synopsis, best_actor)
    log.append(f"Director's Note: {cast_response}")
    
    # Simple Parse
    try:
        title = cast_response.split("Title:")[1].split("|")[0].strip()
        actor_desc = cast_response.split("Actor_Style:")[1].strip()
    except:
        title = "Untitled"
        actor_desc = best_actor['name']

    # 3. Generate Poster (Local SDXL)
    log.append("Generating Poster (Local SDXL)...")
    # Genre from actor known_for
    genre = best_actor['known_for'].split(',')[0]
    
    image = poster_gen.generate_poster(synopsis, title, actor_desc, genre)
    
    return image, "\n".join(log)

def i2t_pipeline(image):
    log = []
    
    # 1. Retrieve Context (Local CLIP)
    log.append("Retrieving similar movies (Local CLIP)...")
    similar = rag.retrieve_similar_poster_images(image)
    log.append(f"Context: Found {len(similar)} similar posters.")
    
    # 2. Generate Synopsis (Gemini Vision)
    log.append("Analyzing Image (Gemini Vision)...")
    synopsis = synopsis_gen.generate_synopsis_from_image(image, similar)
    
    return synopsis, "\n".join(log)

# UI
with gr.Blocks(title="Movie RAG (Gemini Edition)") as demo:
    gr.Markdown("# 🎬 Movie RAG: Gemini & SDXL Edition")
    gr.Markdown("Powered by **Google Gemini 1.5 Flash** (Free) and **Local Stable Diffusion XL**.")
    
    with gr.Tabs():
        # T2I
        with gr.TabItem("Synopsis -> Poster"):
            with gr.Row():
                t_input = gr.Textbox(lines=4, label="Enter Synopsis", placeholder="A sci-fi epic about...")
                t_btn = gr.Button("Generate Poster", variant="primary")
            with gr.Row():
                t_img = gr.Image(label="SDXL Poster")
                t_log = gr.Textbox(label="Process Log")
            t_btn.click(t2i_pipeline, t_input, [t_img, t_log])
            
        # I2T
        with gr.TabItem("Poster -> Synopsis"):
            with gr.Row():
                i_input = gr.Image(type="pil", label="Upload Poster")
                i_btn = gr.Button("Generate Synopsis", variant="primary")
            with gr.Row():
                i_text = gr.Textbox(lines=5, label="Gemini Synopsis")
                i_log = gr.Textbox(label="Process Log")
            i_btn.click(i2t_pipeline, i_input, [i_text, i_log])

if __name__ == "__main__":
    demo.launch(inbrowser=True)
