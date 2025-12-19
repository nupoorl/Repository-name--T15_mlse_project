import google.generativeai as genai
import config

genai.configure(api_key=config.GEMINI_API_KEY)

model_name = config.GEMINI_MODEL
print(f"Testing generation with model: {model_name}")

try:
    model = genai.GenerativeModel(model_name)
    response = model.generate_content("Hello, are you working?")
    print(f"Response: {response.text}")
    print("SUCCESS: Model is working.")
except Exception as e:
    print(f"FAILED: {e}")
