# Mask Detection Fine-tuning

Fine-tune ResNet-50 and Qwen2-VL to detect whether horizontal arrows in synthetic diagrams point to LMASK/HMASK rows.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

### Workflow

# 1. Download base models
python download_models.py

# 2. Generate dataset
python generate_lmask_hmask_dataset.py --n 12000 --seed 123

# 3. Fine-tune models
# Fast
python finetune_resnet.py
# slow, needs GPU or MPS
python finetune_qwen.py

# 4. Benchmark
python benchmark_models.py --test_data eval_dataset.jsonl --num_samples 100
