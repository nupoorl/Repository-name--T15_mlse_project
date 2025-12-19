import google.generativeai as genai
from diffusers import AutoPipelineForText2Image
import torch
import config
from PIL import Image

class GeminiClient:
    def __init__(self):
        genai.configure(api_key=config.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(config.GEMINI_MODEL)

class CastingDirector(GeminiClient):
    def generate_title_and_cast_suggestion(self, synopsis, retrieved_actor):
        prompt = (
            f"Synposis: '{synopsis}'.\n"
            f"Suggested Actor: {retrieved_actor['name']} ({retrieved_actor['known_for']}).\n"
            f"1. Create a catchy Movie Title.\n"
            f"2. Confirm/Suggest actor style.\n"
            f"Format: Title: <title> | Actor_Style: <style>"
        )
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Title: Untitled (Error: {e}) | Actor_Style: {retrieved_actor['name']}"

class PosterGenerator:
    def __init__(self, use_gpu=True):
        self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        print(f"Loading Local SDXL on {self.device}...")
        try:
            # Try loading full SDXL
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                config.T2I_MODEL_LOCAL, 
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                use_safetensors=True
            ).to(self.device)
        except Exception as e:
            print(f"SDXL Load Failed ({e}). Falling back to SD 1.5")
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            ).to(self.device)

    def generate_poster(self, synopsis, title, actor_desc, genre):
        prompt = (
            f"Movie poster for a {genre} movie titled '{title}'. "
            f"Starring {actor_desc}. "
            f"Visuals: {synopsis}. "
            f"Cinematic lighting, high detail, text '{title}'."
        )
        print(f"Generating Promtp: {prompt}")
        image = self.pipe(prompt=prompt, num_inference_steps=25).images[0]
        return image

class SynopsisGenerator(GeminiClient):
    def generate_synopsis_from_image(self, image_pil, similar_movies):
        context = ", ".join([f"{m['title']} ({m['genre']})" for m in similar_movies])
        prompt = [
            f"Analyze this poster. Identify Title, Actors, and predicted Genre.",
            f"Similar movies context: {context}.",
            f"Write a movie synopsis based on these visuals and context.",
            image_pil
        ]
        try:
            response = self.model.generate_content(prompt)
            return response.text
        except Exception as e:
            return f"Gemini Error: {e}"
