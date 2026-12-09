import os
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
from torchvision import transforms
import torch_pruning as tp

from src.model import CheXpertDenseNet121
from src.dataset import CheXpertDataset
from src.paths import resolve_data_root
from src.reproducibility import DEFAULT_SEED, seed_worker, set_seed

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CHECKPOINT_PATH = "checkpoints/best_densenet121.pth"
# Veri kökü: CHEXPERT_DATA_ROOT ortam değişkeni (yoksa ./data)
DATASET_ROOT_DIR = resolve_data_root()
TRAIN_CSV_PATH = os.path.join(DATASET_ROOT_DIR, "train.csv")
SEED = int(os.getenv("SEED", DEFAULT_SEED))
OUTPUT_DIR = "weights"

NUM_CLASSES = 14
BATCH_SIZE = 32
SPARSITY_LEVELS = [0.20, 0.40, 0.60]  # 20%, 40%, 60%
FINETUNE_EPOCHS = 2                   # 2 epochs over CheXpert train set on RTX 3080
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# 1. LOAD YOUR TRAINED BASELINE MODEL
# ==============================================================================
def load_baseline_model() -> nn.Module:
    """Loads a fresh, untouched copy of CheXpertDenseNet121 from checkpoints/."""
    model = CheXpertDenseNet121(num_classes=NUM_CLASSES, pretrained=False)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)

    return model.to(DEVICE)


# ==============================================================================
# 2. CONNECT YOUR CHEXPERT TRAINING DATALOADER
# ==============================================================================
def get_train_dataloader() -> DataLoader:
    """Builds the CheXpert training DataLoader with DenseNet ImageNet normalization."""
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = CheXpertDataset(
        csv_file=TRAIN_CSV_PATH,
        root_dir=DATASET_ROOT_DIR,
        transform=train_transform,
    )

    return DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(SEED),
    )


# ==============================================================================
# 3. FINE-TUNING LOOP (RECOVERS F1 SCORE AFTER PRUNING)
# ==============================================================================
def finetune(model: nn.Module, train_loader: DataLoader, epochs: int = FINETUNE_EPOCHS):
    """Trains surviving weights/channels briefly so F1-score bounces back."""
    model.train()
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    total_batches = len(train_loader)

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if batch_idx % 500 == 0 or batch_idx == total_batches:
                print(
                    f"[Epoch {epoch}/{epochs} | Batch {batch_idx}/{total_batches}] "
                    f"Loss: {running_loss / batch_idx:.4f}"
                )


# ==============================================================================
# 4. EXPORT & VERIFY ONNX (FOR DGX SPARK & RASPBERRY PI 4)
# ==============================================================================
def export_to_onnx(model: nn.Module, onnx_path: str):
    """Exports a PyTorch model to .onnx and verifies it with ONNX Runtime."""
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224, device=DEVICE)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    test_out = session.run(None, {"input": np.random.randn(1, 3, 224, 224).astype(np.float32)})
    assert test_out[0].shape == (1, NUM_CLASSES), f"Unexpected ONNX output shape: {test_out[0].shape}"

    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"-> Exported & Verified ONNX: {onnx_path} ({size_mb:.2f} MB)")


# ==============================================================================
# 5. PIPELINE A: UNSTRUCTURED PRUNING (ZEROES INDIVIDUAL WEIGHTS)
# ==============================================================================
def run_unstructured_pruning(sparsity: float, train_loader: DataLoader):
    tag = int(sparsity * 100)
    print(f"\n--- Running UNSTRUCTURED Pruning ({tag}% sparsity) ---")

    model = load_baseline_model()

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            prune.l1_unstructured(module, name="weight", amount=sparsity)

    finetune(model, train_loader)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            prune.remove(module, "weight")

    pth_path = os.path.join(OUTPUT_DIR, f"unstructured_{tag}.pth")
    onnx_path = os.path.join(OUTPUT_DIR, f"unstructured_{tag}.onnx")
    torch.save(model.state_dict(), pth_path)
    export_to_onnx(model, onnx_path)


# ==============================================================================
# 6. PIPELINE B: STRUCTURED PRUNING (PHYSICALLY REMOVES CHANNELS)
# ==============================================================================
def run_structured_pruning(sparsity: float, train_loader: DataLoader):
    tag = int(sparsity * 100)
    print(f"\n--- Running STRUCTURED Pruning ({tag}% channel removal) ---")

    model = load_baseline_model()
    example_inputs = torch.randn(1, 3, 224, 224, device=DEVICE)

    base_macs, base_params = tp.utils.count_ops_and_params(model, example_inputs)

    importance = tp.importance.MagnitudeImportance(p=1)
    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs,
        importance=importance,
        pruning_ratio=sparsity,
        ignored_layers=[model.densenet.classifier],
    )
    pruner.step()

    pruned_macs, pruned_params = tp.utils.count_ops_and_params(model, example_inputs)
    print(
        f"    Params: {base_params/1e6:.2f}M -> {pruned_params/1e6:.2f}M | "
        f"MACs: {base_macs/1e9:.2f}G -> {pruned_macs/1e9:.2f}G"
    )

    finetune(model, train_loader)

    pth_path = os.path.join(OUTPUT_DIR, f"structured_{tag}_full.pth")
    onnx_path = os.path.join(OUTPUT_DIR, f"structured_{tag}.onnx")
    torch.save(model, pth_path)
    export_to_onnx(model, onnx_path)


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    set_seed(SEED)
    print(f"Using device: {DEVICE} | seed: {SEED}")

    print("\n--- Exporting Baseline Model (0% pruned) ---")
    baseline_model = load_baseline_model()
    export_to_onnx(baseline_model, os.path.join(OUTPUT_DIR, "baseline_densenet121.onnx"))

    print("\n--- Loading CheXpert Training Data ---")
    train_loader = get_train_dataloader()
    print(f"Loaded {len(train_loader.dataset)} training images ({len(train_loader)} batches).")

    for ratio in SPARSITY_LEVELS:
        run_unstructured_pruning(ratio, train_loader)
        run_structured_pruning(ratio, train_loader)

    print("\nAll models pruned, fine-tuned, verified, and exported to weights/!")