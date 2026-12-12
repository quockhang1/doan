import sys
import os
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = "allenai/Molmo2-4B"

def check_system():
    print("=== System Diagnostic ===")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM Total: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    else:
        print("WARNING: Running on CPU (no CUDA detected).")

def load_molmo(use_quantization=True):
    """
    Loads Molmo2-4B processor and model with 4-bit quantization for 4GB VRAM.
    """
    check_system()
    print(f"\n[1/2] Loading Processor for {MODEL_ID}...")
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        trust_remote_code=True
    )

    print(f"[2/2] Loading Model weights for {MODEL_ID}...")
    kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
        "dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
    }

    if use_quantization and torch.cuda.is_available():
        try:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4"
            )
            print("[INFO] Using 4-bit quantization (bitsandbytes) to fit 4GB VRAM.")
        except Exception as e:
            print(f"[WARNING] Could not enable 4-bit quantization: {e}")

    try:
        model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs)
    except Exception as e1:
        print(f"[INFO] AutoModelForImageTextToText failed ({e1}), trying AutoModelForCausalLM...")
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)

    print("\n[SUCCESS] Molmo2-4B model loaded successfully into memory!")
    return processor, model

def ask_molmo(processor, model, image_input, text_prompt: str):
    """
    image_input can be a PIL.Image, file path, or URL.
    """
    if isinstance(image_input, str):
        if image_input.startswith("http://") or image_input.startswith("https://"):
            import requests
            image = Image.open(requests.get(image_input, stream=True).raw).convert("RGB")
        else:
            image = Image.open(image_input).convert("RGB")
    else:
        image = image_input

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": text_prompt}
            ]
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(model.device)

    print(f"\nAsking Molmo2-4B: '{text_prompt}'...")
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=256)

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
    response = processor.decode(generated_tokens, skip_special_tokens=True)
    return response

if __name__ == "__main__":
    print("=== Testing Molmo2-4B Loader ===")
    processor, model = load_molmo(use_quantization=True)
    
    sample_url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"
    prompt = "What animal is on the candy?"
    print(f"\nTest Image URL: {sample_url}")
    answer = ask_molmo(processor, model, sample_url, prompt)
    print(f"\nAI Response:\n{answer}")
