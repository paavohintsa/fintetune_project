# finetune_resnet.py
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import ResNetForImageClassification
from peft import LoraConfig, get_peft_model
import json
import base64
from PIL import Image
import io
from torchvision import transforms
from peft import LoraConfig, get_peft_model, PeftModel



class MaskDataset(Dataset):
    def __init__(self, jsonl_path):
        with open(jsonl_path) as f:
            self.data = [json.loads(line) for line in f]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        img = Image.open(io.BytesIO(base64.b64decode(item['image']))).convert('RGB')
        
        # Parse the label from conversations
        assistant_response = item['conversations'][1]['value']
        hmask = assistant_response.get('HMASK', False)
        lmask = assistant_response.get('LMASK', False)
        
        # Map to class index: both=0, HMASK only=1, LMASK only=2, neither=2
        if hmask and lmask:
            label_idx = 0
        elif hmask:
            label_idx = 1
        elif lmask:
            label_idx = 2
        else:
            label_idx = 3  # neither
        
        return {
            'pixel_values': self.transform(img),
            'labels': torch.tensor(label_idx)
        }

def finetune_resnet(model_path, train_file, output_dir, epochs=3):
    from collections import Counter
    dataset = MaskDataset(train_file)
    labels = [dataset[i]['labels'].item() for i in range(len(dataset))]
    print(Counter(labels))

    model = ResNetForImageClassification.from_pretrained(
    model_path,
    num_labels=4,
    id2label={0: "BOTH", 1: "HMASK", 2: "LMASK", 3: "NEITHER"},
    label2id={"BOTH": 0, "HMASK": 1, "LMASK": 2, "NEITHER": 3},
    ignore_mismatched_sizes=True
)
    
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["convolution"],
        lora_dropout=0.1
    )
    model = get_peft_model(model, lora_config)
    
    dataset = MaskDataset(train_file)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    head_params = [p for n, p in model.named_parameters() if 'classifier' in n]
    lora_params = [p for n, p in model.named_parameters() if 'lora' in n]
    optimizer = torch.optim.AdamW([
        {'params': head_params, 'lr': 1e-3},
        {'params': lora_params, 'lr': 1e-5}
    ])
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        batch_num = 0
        for batch_idx, batch in enumerate(loader):
            batch_num += 1
            #print(f"working on batch {batch_num}")
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()

            avg_loss = total_loss / (batch_idx + 1)
            #print(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx+1}/{len(loader)}, Avg Loss: {avg_loss:.4f}")
    
        
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(loader):.4f}")
    
    model.save_pretrained(output_dir)

    # Merge LoRA weights into base model
    base_model = ResNetForImageClassification.from_pretrained(model_path, num_labels=4, ignore_mismatched_sizes=True)
    merged_model = PeftModel.from_pretrained(base_model, output_dir).merge_and_unload()
    merged_dir = output_dir + "_merged"
    merged_model.save_pretrained(merged_dir)
    print(f"Merged model saved to {merged_dir}")

if __name__ == "__main__":
    finetune_resnet("./mask_model", "train_data.jsonl", "./finetuned_resnet")
