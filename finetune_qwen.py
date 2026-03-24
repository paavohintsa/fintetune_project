# finetune_qwen.py
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model
import json
import base64
from PIL import Image
import io

class MaskDataset(Dataset):
    def __init__(self, jsonl_path, processor, limit=None):
        with open(jsonl_path) as f:
            self.data = [json.loads(line) for i, line in enumerate(f) if limit is None or i < limit]
        self.processor = processor

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img = Image.open(io.BytesIO(base64.b64decode(item['image']))).convert('RGB')

        conv = item['conversations']
        answer = json.dumps(conv[1]['value'])

        messages = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": conv[0]['value']},
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": answer},
            ]},
        ]
        prompt = self.processor.apply_chat_template(messages, tokenize=False)
        inputs = self.processor(text=[prompt], images=[img], return_tensors="pt", padding=True)

        input_ids = inputs.input_ids.squeeze(0)
        labels = input_ids.clone()

        # Mask prompt tokens — only train on the assistant answer
        prompt_only_msgs = [
            {"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": conv[0]['value']},
            ]},
        ]
        prompt_only = self.processor.apply_chat_template(prompt_only_msgs, add_generation_prompt=True, tokenize=False)
        prompt_ids = self.processor(text=[prompt_only], images=[img], return_tensors="pt").input_ids
        labels[:prompt_ids.shape[1]] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": inputs.attention_mask.squeeze(0),
            "pixel_values": inputs.pixel_values.squeeze(0),
            "image_grid_thw": inputs.image_grid_thw.squeeze(0),
            "labels": labels,
        }

def finetune_qwen(model_name, train_file, output_dir, epochs=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True
    )
    processor = AutoProcessor.from_pretrained(model_name)

    # Freeze vision encoder
    for name, param in model.named_parameters():
        if "visual" in name:
            param.requires_grad = False

    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout=0.1,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.to(device)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    dataset = MaskDataset(train_file, processor, limit=None)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    grad_accum = 8

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / grad_accum
            loss.backward()

            if (i + 1) % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()

            total_loss += loss.item() * grad_accum

            if (i + 1) % 100 == 0:
                print(f"  Epoch {epoch+1}, Step {i+1}/{len(loader)}, Loss: {total_loss/(i+1):.4f}")

        # Handle leftover gradients
        if len(loader) % grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(loader):.4f}")

    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"✓ Saved to {output_dir}")

if __name__ == "__main__":
    finetune_qwen("Qwen/Qwen2-VL-2B-Instruct", "train_data.jsonl", "./qwen-lora")
