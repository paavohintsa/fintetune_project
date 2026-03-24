# benchmark_models.py
import json
import base64
import io
import os
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification, AutoProcessor
from typing import Dict, List, Tuple

def get_cached_model_names() -> List[str]:
    """Return list of model names available in HuggingFace cache."""
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if not hf_cache.exists():
        return []
    return [
        d.name.replace("models--", "").replace("--", "/")
        for d in hf_cache.iterdir()
        if d.is_dir() and d.name.startswith("models--")
    ]

def check_downloaded_models():
    """Check which models are already downloaded locally and in HuggingFace cache."""
    print("=== Checking for Downloaded Models ===\n")
    
    local_models = []
    for path in ["mask_model", "finetuned_resnet_merged", "qwen-lora"]:
        if os.path.exists(path) and os.path.isdir(path):
            local_models.append(path)
            print(f"✓ Found local model: {path}")
    
    cached = get_cached_model_names()
    if cached:
        print(f"\n✓ HuggingFace cache contains {len(cached)} models:")
        for model in cached[:10]:
            print(f"  - {model}")
        if len(cached) > 10:
            print(f"  ... and {len(cached) - 10} more")
    
    print(f"\nLocal models ready for testing: {local_models}\n")
    return local_models

def load_test_data(jsonl_path: str, limit: int = None) -> List[Dict]:
    data = []
    with open(jsonl_path, "r") as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            data.append(json.loads(line))
    return data

def decode_image(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB")

def parse_mask_prediction(response: str) -> Tuple[bool, bool]:
    try:
        idx = response.find('{')
        if idx != -1:
            end = response.find('}', idx)
            if end != -1:
                obj = json.loads(response[idx:end+1])
                return bool(obj.get("LMASK", False)), bool(obj.get("HMASK", False))
    except (json.JSONDecodeError, ValueError):
        pass
    resp_lower = response.lower()
    pred_lmask = "lmask" in resp_lower and ("true" in resp_lower or "yes" in resp_lower)
    pred_hmask = "hmask" in resp_lower and ("true" in resp_lower or "yes" in resp_lower)
    return pred_lmask, pred_hmask

def evaluate_resnet_model(model_path: str, test_data: List[Dict]) -> Dict:
    model = AutoModelForImageClassification.from_pretrained(model_path)
    processor = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
    model.eval()
    
    correct = 0
    total = len(test_data)
    
    with torch.no_grad():
        for item in test_data:
            img = decode_image(item["image"])
            inputs = processor(images=img, return_tensors="pt")
            outputs = model(**inputs)
            pred = outputs.logits.argmax(dim=1).item()
            
            gt = item["conversations"][1]["value"]
            gt_lmask = gt.get("LMASK", False)
            gt_hmask = gt.get("HMASK", False)
            
            if pred == 0 and gt_lmask and gt_hmask:
                correct += 1
            elif pred == 1 and gt_hmask and not gt_lmask:
                correct += 1
            elif pred == 2 and gt_lmask and not gt_hmask:
                correct += 1
            elif pred == 3 and not gt_lmask and not gt_hmask:
                correct += 1
    
    return {"accuracy": correct / total, "correct": correct, "total": total}

def _evaluate_vlm(model, processor, test_data: List[Dict], build_prompt, decode_response) -> Dict:
    """Shared evaluation loop for vision-language models."""
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)

    correct = 0
    total = len(test_data)

    for item in test_data:
        img = decode_image(item["image"])
        inputs = build_prompt(processor, img)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=100)

        response = decode_response(processor, outputs, inputs)
        pred_lmask, pred_hmask = parse_mask_prediction(response)

        gt = item["conversations"][1]["value"]
        if pred_lmask == gt.get("LMASK", False) and pred_hmask == gt.get("HMASK", False):
            correct += 1

    return {"accuracy": correct / total, "correct": correct, "total": total}

def _qwen_build_prompt(processor, img):
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": 'Analyze this image for masking. Reply with JSON: {"LMASK": true/false, "HMASK": true/false}'}
    ]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    return processor(text=[prompt], images=[img], return_tensors="pt")

def _qwen_decode(processor, outputs, inputs):
    generated_ids = outputs[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

def evaluate_qwen2vl_zeroshot(test_data: List[Dict]) -> Dict:
    from transformers import Qwen2VLForConditionalGeneration
    model_name = "Qwen/Qwen2-VL-2B-Instruct"
    model = Qwen2VLForConditionalGeneration.from_pretrained(model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    processor = AutoProcessor.from_pretrained(model_name)
    return _evaluate_vlm(model, processor, test_data, _qwen_build_prompt, _qwen_decode)

def evaluate_qwen2vl_lora(lora_path: str, test_data: List[Dict]) -> Dict:
    from transformers import Qwen2VLForConditionalGeneration
    from peft import PeftModel
    base_name = "Qwen/Qwen2-VL-2B-Instruct"
    model = Qwen2VLForConditionalGeneration.from_pretrained(base_name, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, lora_path)
    processor = AutoProcessor.from_pretrained(base_name)
    return _evaluate_vlm(model, processor, test_data, _qwen_build_prompt, _qwen_decode)

def _run_benchmark(name, fn, results):
    print(f"Testing: {name}...")
    try:
        results[name] = fn()
        if "error" not in results[name]:
            print(f"  Accuracy: {results[name]['accuracy']:.2%}")
            print(f"  Correct: {results[name]['correct']}/{results[name]['total']}\n")
    except Exception as e:
        print(f"  Error: {e}\n")
        results[name] = {"error": str(e)}

def benchmark_models(test_data_path: str, num_samples: int = 100):
    print("=== Model Benchmark Test ===\n")
    
    available_models = check_downloaded_models()
    cached_models = get_cached_model_names()
    
    print(f"Loading test data from {test_data_path}...")
    test_data = load_test_data(test_data_path, limit=num_samples)
    print(f"Loaded {len(test_data)} test samples\n")
    
    results = {}
    
    if "mask_model" in available_models:
        _run_benchmark("resnet_classifier", lambda: evaluate_resnet_model("mask_model", test_data), results)

    if "finetuned_resnet_merged" in available_models:
        _run_benchmark("finetuned_resnet_classifier", lambda: evaluate_resnet_model("finetuned_resnet_merged", test_data), results)

    if "Qwen/Qwen2-VL-2B-Instruct" in cached_models:
        _run_benchmark("qwen2vl_zeroshot", lambda: evaluate_qwen2vl_zeroshot(test_data), results)

    if "qwen-lora" in available_models:
        _run_benchmark("qwen2vl_lora", lambda: evaluate_qwen2vl_lora("qwen-lora", test_data), results)

    print("=== Benchmark Summary ===")
    for model_name, result in results.items():
        if "error" not in result:
            print(f"{model_name}: {result['accuracy']:.2%} ({result['correct']}/{result['total']})")
        else:
            print(f"{model_name}: Error - {result['error']}")
    
    return results

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark mask detection models")
    parser.add_argument("--test_data", default="eval_dataset.jsonl", help="Path to test JSONL file")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of test samples to use")
    args = parser.parse_args()
    
    benchmark_models(args.test_data, args.num_samples)