# debug_qwen.py
# This is an easy way to verify that models do what they are supposed to do
import json, base64, io, torch, time, signal

def timeout_handler(signum, frame):
    raise TimeoutError("Generation timed out after 120s")

def run():
    from PIL import Image
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from peft import PeftModel
    from usables.benchmark_models import parse_mask_prediction

    data = []
    with open("eval_dataset.jsonl") as f:
        for i, line in enumerate(f):
            if i >= 10:
                break
            data.append(json.loads(line))

    base_name = "Qwen/Qwen2-VL-2B-Instruct"
    print("Loading Qwen2-VL + LoRA...")
    processor = AutoProcessor.from_pretrained(base_name)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base_name, torch_dtype=torch.float16, low_cpu_mem_usage=True
    )
    model = PeftModel.from_pretrained(model, "qwen-lora")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device).eval()
    print("Ready.\n")

    correct = 0

    for i, item in enumerate(data):
        img = Image.open(io.BytesIO(base64.b64decode(item["image"]))).convert("RGB")
        gt = item["conversations"][1]["value"]

        img.save(f"debug_qwen_sample_{i}.png")
        img.show(title=f"Sample {i}")

        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": 'Analyze this image for masking. Reply with JSON: {"LMASK": true/false, "HMASK": true/false}'}
        ]}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=[prompt], images=[img], return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(120)
        try:
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=100)
            signal.alarm(0)
            generated_ids = out[:, inputs["input_ids"].shape[1]:]
            generated = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            elapsed = time.time() - t0
        except TimeoutError:
            signal.alarm(0)
            generated = "TIMED OUT"
            elapsed = 120

        pred_l, pred_h = parse_mask_prediction(generated)
        gt_l = gt.get("LMASK", False)
        gt_h = gt.get("HMASK", False)
        match = pred_l == gt_l and pred_h == gt_h
        if match:
            correct += 1

        print(f"[{i}] ({elapsed:.1f}s) GT: LMASK={gt_l} HMASK={gt_h}")
        print(f"    Output: {generated}")
        print(f"    Parsed: LMASK={pred_l} HMASK={pred_h} → {'✓' if match else '✗'}")
        print()

    print(f"Result: {correct}/10 correct")

if __name__ == "__main__":
    run()
