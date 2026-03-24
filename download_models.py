# download_models.py
import torch

def download_resnet():
    """Download ResNet-50 as the base classification model."""
    print("=== Downloading ResNet-50 (microsoft/resnet-50) ===")
    print("Size: ~100MB\n")

    from transformers import ResNetForImageClassification, AutoImageProcessor

    model_name = "microsoft/resnet-50"
    output_dir = "./mask_model"

    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = ResNetForImageClassification.from_pretrained(model_name)
        processor.save_pretrained(output_dir)
        model.save_pretrained(output_dir)
        print(f"✓ ResNet-50 saved to {output_dir}\n")
        return True
    except Exception as e:
        print(f"✗ Error: {e}\n")
        return False

def download_qwen2vl():
    """Download Qwen2-VL-2B-Instruct."""
    print("=== Downloading Qwen2-VL (Qwen/Qwen2-VL-2B-Instruct) ===")
    print("Size: ~4GB\n")

    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

    model_name = "Qwen/Qwen2-VL-2B-Instruct"

    try:
        processor = AutoProcessor.from_pretrained(model_name)
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=torch.float16, low_cpu_mem_usage=True
        )
        # Just cache in HuggingFace hub, no local save needed
        print(f"✓ Qwen2-VL cached in HuggingFace hub\n")
        return True
    except Exception as e:
        print(f"✗ Error: {e}\n")
        return False

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download models for mask detection")
    parser.add_argument("--models", nargs="+", choices=["resnet", "qwen2vl", "all"],
                        default=["all"],
                        help="Which models to download")
    args = parser.parse_args()

    models = args.models
    if "all" in models:
        models = ["resnet", "qwen2vl"]

    print("Starting model downloads...\n")

    results = {}
    if "resnet" in models:
        results["resnet"] = download_resnet()
    if "qwen2vl" in models:
        results["qwen2vl"] = download_qwen2vl()

    print("\n=== Download Summary ===")
    for model, success in results.items():
        print(f"{model}: {'✓ Success' if success else '✗ Failed'}")
