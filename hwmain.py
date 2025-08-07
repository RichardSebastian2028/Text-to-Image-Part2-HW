import os
import requests
from PIL import Image
from io import BytesIO
from config import HF_API_KEY

IMAGE_MODEL = "nlpconnect/vit-gpt2-image-captioning"
TEXT_MODEL = "gpt2"
SD_MODEL = "stabilityai/stable-diffusion-2-1"

def query_hf(api_url, payload=None, files=None):
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}
    response = requests.post(api_url, headers=headers, json=payload, files=files)
    response.raise_for_status()
    return response

def get_caption(image_path):
    api_url = f"https://api-inference.huggingface.co/models/{IMAGE_MODEL}"
    with open(image_path, "rb") as f:
        files = {"file": f}
        response = query_hf(api_url, files=files)
        result = response.json()
        return result[0].get("generated_text", "")

def generate_text(prompt, max_new_tokens=60):
    api_url = f"https://api-inference.huggingface.co/models/{TEXT_MODEL}"
    payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_new_tokens}}
    response = query_hf(api_url, payload=payload)
    result = response.json()
    return result[0].get("generated_text", "")

def generate_image(prompt):
    api_url = f"https://api-inference.huggingface.co/models/{SD_MODEL}"
    payload = {"inputs": prompt}
    response = query_hf(api_url, payload=payload)
    image = Image.open(BytesIO(response.content))
    image.save("generated_image.png")
    print("Generated image saved as generated_image.png")

def main():
    image_path = input("Enter image path: ")
    if not os.path.exists(image_path):
        print("Image not found.")
        return

    caption = get_caption(image_path)
    print(f"Caption: {caption}")

    description_prompt = f"Expand this caption into a detailed description (30 words): {caption}"
    description = generate_text(description_prompt, max_new_tokens=40)
    print(f"Description: {description}")

    summary_prompt = f"Summarize the image described by this caption in 50 words: {caption}"
    summary = generate_text(summary_prompt, max_new_tokens=60)
    print(f"Summary: {summary}")

    creative_prompt = input("Enter a creative prompt for text-to-image generation (or use the description above): ")
    if not creative_prompt.strip():
        creative_prompt = description
    generate_image(creative_prompt)

if __name__ == "__main__":
    main()