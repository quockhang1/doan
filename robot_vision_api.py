#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robot Vision Server powered by Molmo2-4B
----------------------------------------
Provides REST API & Web UI to process camera feeds and images with Allen AI's Molmo2-4B Vision-Language Model.
"""

import os
import sys
import io
import time
import base64
import torch
from PIL import Image
from flask import Flask, render_template_string, request, jsonify

app = Flask(__name__)

# Global variables for model loading
processor = None
model = None
model_lock = threading.Lock()

MODEL_ID = "allenai/Molmo2-4B"

def get_model():
    global processor, model
    if model is not None and processor is not None:
        return processor, model

    with model_lock:
        if model is not None and processor is not None:
            return processor, model

        print(f"[INFO] Loading {MODEL_ID} processor...")
        from transformers import AutoProcessor, AutoModelForImageTextToText, AutoModelForCausalLM, BitsAndBytesConfig
        
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        
        print(f"[INFO] Loading {MODEL_ID} model onto GPU/CPU...")
        kwargs = {
            "trust_remote_code": True,
            "device_map": "auto",
            "dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
        }
        
        # Try loading with 4-bit quantization if bitsandbytes is available
        if torch.cuda.is_available():
            try:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4"
                )
                print("[INFO] Using 4-bit quantization for 4GB VRAM optimization.")
            except Exception as e:
                print(f"[INFO] Running without 4-bit quantization: {e}")

        try:
            model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **kwargs)
        except Exception as e1:
            print(f"[INFO] AutoModelForImageTextToText failed ({e1}), falling back to AutoModelForCausalLM...")
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)

        print("[SUCCESS] Molmo2-4B model loaded successfully!")
        return processor, model

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Robot Vision AI - Molmo2-4B</title>
    <style>
        body { font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 20px; }
        .container { max-width: 900px; margin: 0 auto; background: #1e293b; padding: 30px; border-radius: 12px; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
        h1 { color: #38bdf8; text-align: center; margin-bottom: 5px; }
        p.sub { text-align: center; color: #94a3b8; margin-top: 0; }
        .card { background: #0f172a; padding: 20px; border-radius: 8px; margin-bottom: 20px; border: 1px solid #334155; }
        input[type="file"], textarea, button, input[type="text"] { width: 100%; box-sizing: border-box; margin-top: 10px; padding: 12px; border-radius: 6px; border: 1px solid #475569; background: #1e293b; color: #fff; font-size: 15px; }
        button { background: #0284c7; font-weight: bold; cursor: pointer; border: none; transition: background 0.2s; margin-top: 15px; }
        button:hover { background: #0369a1; }
        #preview { max-width: 100%; max-height: 400px; display: block; margin: 15px auto; border-radius: 8px; border: 2px solid #38bdf8; }
        .result-box { background: #090d16; padding: 15px; border-radius: 8px; border-left: 4px solid #38bdf8; min-height: 80px; white-space: pre-wrap; font-family: monospace; }
        .spinner { display: none; text-align: center; color: #38bdf8; font-weight: bold; margin: 15px 0; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 Robot Vision AI</h1>
        <p class="sub">Powered by AllenAI Molmo2-4B Vision Model</p>

        <div class="card">
            <h3>1. Select or Capture Image</h3>
            <input type="file" id="imageInput" accept="image/*" onchange="previewImage()">
            <img id="preview" style="display:none;" alt="Preview">
        </div>

        <div class="card">
            <h3>2. Visual Question / Prompt</h3>
            <input type="text" id="promptInput" value="Describe what you see in this image in detail." placeholder="Ask a question about the image...">
            <button onclick="analyzeImage()">Analyze Image with Molmo2-4B</button>
        </div>

        <div class="spinner" id="spinner">⏳ Processing image with Molmo2-4B... Please wait...</div>

        <div class="card">
            <h3>3. AI Vision Response</h3>
            <div class="result-box" id="result">Result will appear here...</div>
        </div>
    </div>

    <script>
        function previewImage() {
            const file = document.getElementById('imageInput').files[0];
            const preview = document.getElementById('preview');
            if (file) {
                preview.src = URL.createObjectURL(file);
                preview.style.display = 'block';
            }
        }

        async function analyzeImage() {
            const fileInput = document.getElementById('imageInput');
            const promptInput = document.getElementById('promptInput');
            const resultBox = document.getElementById('result');
            const spinner = document.getElementById('spinner');

            if (!fileInput.files[0]) {
                alert('Please select an image first!');
                return;
            }

            const formData = new FormData();
            formData.append('image', fileInput.files[0]);
            formData.append('prompt', promptInput.value);

            spinner.style.display = 'block';
            resultBox.innerText = 'Analyzing...';

            try {
                const res = await fetch('/api/analyze', { method: 'POST', body: formData });
                const data = await res.json();
                if (data.status === 'success') {
                    resultBox.innerText = data.response;
                } else {
                    resultBox.innerText = 'Error: ' + data.error;
                }
            } catch (err) {
                resultBox.innerText = 'Network error: ' + err.message;
            } finally {
                spinner.style.display = 'none';
            }
        }
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/api/status", methods=["GET"])
def status():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_free = (torch.cuda.mem_get_info()[0] / (1024**3)) if torch.cuda.is_available() else 0
    return jsonify({
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "vram_free_gb": round(vram_free, 2),
        "model_loaded": model is not None
    })

@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"status": "error", "error": "No image file provided"}), 400
    
    prompt = request.form.get("prompt", "Describe this image.")
    file = request.files["image"]
    
    try:
        img = Image.open(file.stream).convert("RGB")
        proc, mod = get_model()

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        inputs = proc.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt"
        ).to(mod.device)

        start_time = time.time()
        with torch.no_grad():
            outputs = mod.generate(**inputs, max_new_tokens=256)
        
        gen_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
        response_text = proc.decode(gen_tokens, skip_special_tokens=True)
        elapsed = round(time.time() - start_time, 2)

        return jsonify({
            "status": "success",
            "prompt": prompt,
            "response": response_text,
            "inference_time_sec": elapsed
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500

if __name__ == "__main__":
    print("Starting Robot Vision AI Server on http://0.0.0.0:5001")
    app.run(host="0.0.0.0", port=5001, debug=False)
