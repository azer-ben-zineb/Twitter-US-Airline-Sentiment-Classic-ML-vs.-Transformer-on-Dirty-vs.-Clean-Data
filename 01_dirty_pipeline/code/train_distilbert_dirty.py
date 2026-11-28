"""
Fine-tune and evaluate DistilBERT (distilbert-base-uncased) on the DIRTY dataset
using the local NVIDIA GPU (CUDA) with mixed precision (FP16) and automatic
OOM batch-size fallback with gradient accumulation.

Also exposes `run_distilbert_experiment(...)` for reuse by the clean pipeline.
"""

from __future__ import annotations

# --- Block 1: Imports, project paths, and fixed training hyperparameters ---
import argparse
import gc
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.make_split import build_dirty_datasets
from common.metrics_utils import ID2LABEL, LABEL2ID, LABELS, evaluate_and_save_results

MODEL_CHECKPOINT = "distilbert-base-uncased"
SEED = 42
USE_FP16 = True
QUICK_MODE = False
LEARNING_RATE = 2e-5
VAL_FRACTION = 0.10


# --- Block 2: Deterministic seeding, PyTorch Dataset wrapper, and VRAM batch sizing ---
def set_all_seeds(seed: int = SEED) -> None:
    """Fix seeds across Python, NumPy, and PyTorch CUDA for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Enforce deterministic cuDNN kernels (note: minor GPU non-determinism can still occur).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TweetDataset(Dataset):
    """Pre-tokenized PyTorch Dataset mapping index -> {input_ids, attention_mask, labels}."""

    def __init__(self, encodings: dict, labels: list[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def get_initial_batch_size(vram_gb: float) -> int:
    """Choose default batch size by VRAM: 32 for >=8 GB (7.5+ GiB), 16 for <=6 GB."""
    return 32 if vram_gb >= 7.5 else 16


# --- Block 3: Core GPU fine-tuning loop (FP16 autocast, GradScaler, validation) ---
def _train_with_batch_size(
    *,
    train_dataset: TweetDataset,
    val_dataset: TweetDataset,
    batch_size: int,
    grad_accum_steps: int,
    epochs: int,
    use_fp16: bool,
    device: torch.device,
    num_workers: int,
    experiment_name: str,
):
    """Run full fine-tuning loop for a given batch size and gradient accumulation factor."""
    set_all_seeds(SEED)

    # pin_memory=True speeds up host-to-GPU DMA transfers each batch.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size * 2,
        shuffle=False,
        pin_memory=True,
        num_workers=num_workers,
    )

    # Load pre-trained DistilBERT + fresh 3-class classification head; fallback to local cache if offline.
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_CHECKPOINT,
            num_labels=len(LABELS),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )
    except OSError:
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_CHECKPOINT,
            num_labels=len(LABELS),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            local_files_only=True,
        )
    model.to(device)

    # Configure AdamW optimizer, 10% linear warmup schedule, and FP16 gradient scaler.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_update_steps = max(1, (len(train_loader) // grad_accum_steps) * epochs)
    warmup_steps = int(0.1 * total_update_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_update_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    # Reset peak VRAM counter so we measure exact training allocation for this run.
    torch.cuda.reset_peak_memory_stats(device)
    epoch_history = []
    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"[{experiment_name}] Epoch {epoch}/{epochs} (bs={batch_size}, accum={grad_accum_steps})",
            leave=True,
        )
        for step, batch in pbar:
            # Transfer tensors asynchronously onto the CUDA device.
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            # Forward pass under FP16 mixed precision; scale loss for gradient accumulation.
            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss / grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += outputs.loss.item()

            # Step optimizer once `grad_accum_steps` micro-batches (or final partial batch) complete.
            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            pbar.set_postfix({"loss": f"{outputs.loss.item():.4f}"})

        avg_train_loss = running_loss / max(1, len(train_loader))

        # Validation pass (10% held out from TRAIN split only; test set is untouched).
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                val_loss += outputs.loss.item()

        avg_val_loss = val_loss / max(1, len(val_loader))
        ep_time = time.perf_counter() - ep_start
        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": float(avg_train_loss),
                "val_loss": float(avg_val_loss),
                "epoch_time_sec": float(ep_time),
            }
        )
        print(
            f"[{experiment_name}] Epoch {epoch}/{epochs} | "
            f"Train Loss={avg_train_loss:.4f} | Val Loss={avg_val_loss:.4f} | "
            f"Time={ep_time:.2f}s"
        )

    total_train_time = time.perf_counter() - train_start
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return model, epoch_history, total_train_time, peak_mem_mb


# --- Block 4: End-to-end experiment runner (GPU guard, tokenization, OOM retry, eval) ---
def run_distilbert_experiment(
    *,
    experiment_name: str,
    data_version: str,
    train_csv: Path,
    test_csv: Path,
    text_col: str,
    model_dir: Path,
    results_dir: Path,
    use_fp16: bool = USE_FP16,
    quick_mode: bool = QUICK_MODE,
) -> dict:
    """Fine-tune DistilBERT on GPU and evaluate on the test set."""
    # Enforce GPU-first policy: abort with a clear error instead of falling back to CPU.
    if not torch.cuda.is_available():
        print(
            f"ERROR [{experiment_name}]: CUDA is not available. "
            "GPU is required for DistilBERT training; stopping instead of falling back to CPU.",
            file=sys.stderr,
        )
        sys.exit(1)

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    cuda_version = torch.version.cuda

    set_all_seeds(SEED)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Full mode uses max_length=64, 3 epochs; QUICK_MODE uses 48 / 2 epochs for fast smoke checks.
    max_length = 48 if quick_mode else 64
    epochs = 2 if quick_mode else 3
    num_workers = 0 if os.name == "nt" else 2

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    if quick_mode:
        train_df, _ = train_test_split(
            train_df,
            train_size=2000,
            random_state=SEED,
            stratify=train_df["airline_sentiment"],
        )
        train_df = train_df.reset_index(drop=True)
        print(f"[{experiment_name}] QUICK_MODE enabled: {len(train_df)} train rows, max_length={max_length}, epochs={epochs}.")

    # Split 10% stratified validation subset strictly from TRAIN data only.
    tr_df, val_df = train_test_split(
        train_df,
        test_size=VAL_FRACTION,
        random_state=SEED,
        stratify=train_df["airline_sentiment"],
    )
    tr_texts = tr_df[text_col].fillna("").astype(str).tolist()
    tr_labels = [LABEL2ID[lbl] for lbl in tr_df["airline_sentiment"]]
    val_texts = val_df[text_col].fillna("").astype(str).tolist()
    val_labels = [LABEL2ID[lbl] for lbl in val_df["airline_sentiment"]]

    test_texts = test_df[text_col].fillna("").astype(str).tolist()
    test_labels_str = test_df["airline_sentiment"].tolist()
    test_labels = [LABEL2ID[lbl] for lbl in test_labels_str]
    test_row_ids = test_df["row_id"].to_numpy()
    raw_texts = test_df["text"].fillna("").astype(str).tolist()

    print(
        f"[{experiment_name}] GPU={gpu_name} ({vram_gb:.2f} GB) | CUDA={cuda_version} | "
        f"fp16={use_fp16} | train={len(tr_texts)}, val={len(val_texts)}, test={len(test_texts)}"
    )

    # Tokenize train, validation, and test splits into padded PyTorch tensors.
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT, local_files_only=True)
    tr_enc = tokenizer(tr_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    val_enc = tokenizer(val_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    test_enc = tokenizer(test_texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")

    train_dataset = TweetDataset(tr_enc, tr_labels)
    val_dataset = TweetDataset(val_enc, val_labels)
    test_dataset = TweetDataset(test_enc, test_labels)

    # Automatic OOM fallback loop: halve batch size and double gradient accumulation steps.
    target_effective_bs = get_initial_batch_size(vram_gb)
    batch_size = target_effective_bs
    grad_accum = 1
    oom_fallback = False

    model = None
    epoch_history = []
    train_time_sec = 0.0
    peak_mem_mb = 0.0

    while batch_size >= 1:
        try:
            model, epoch_history, train_time_sec, peak_mem_mb = _train_with_batch_size(
                train_dataset=train_dataset,
                val_dataset=val_dataset,
                batch_size=batch_size,
                grad_accum_steps=grad_accum,
                epochs=epochs,
                use_fp16=use_fp16,
                device=device,
                num_workers=num_workers,
                experiment_name=experiment_name,
            )
            break
        except torch.cuda.OutOfMemoryError:
            oom_fallback = True
            new_bs = batch_size // 2
            if new_bs < 1:
                raise RuntimeError(f"[{experiment_name}] CUDA OOM even at batch_size=1.")
            grad_accum = target_effective_bs // new_bs
            print(
                f"WARNING [{experiment_name}]: CUDA OutOfMemoryError at batch_size={batch_size}. "
                f"Retrying with batch_size={new_bs} and gradient_accumulation_steps={grad_accum}."
            )
            batch_size = new_bs
            del model
            model = None
            gc.collect()
            torch.cuda.empty_cache()

    # --- Block 5: GPU test-set inference, model saving, evaluation, and VRAM cleanup ---
    test_loader = DataLoader(
        test_dataset,
        batch_size=max(16, batch_size * 2),
        shuffle=False,
        pin_memory=True,
        num_workers=num_workers,
    )
    model.eval()
    all_logits = []
    infer_start = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits.append(outputs.logits.float().cpu())
    # Synchronize CUDA before stopping timer so GPU work is fully finished.
    torch.cuda.synchronize()
    inference_time_sec = time.perf_counter() - infer_start

    logits_tensor = torch.cat(all_logits, dim=0)
    probs = torch.softmax(logits_tensor, dim=-1).numpy()
    pred_ids = np.argmax(probs, axis=-1)
    y_pred = [ID2LABEL[int(i)] for i in pred_ids]

    # Save fine-tuned model weights and tokenizer config.
    save_subdir = model_dir / "distilbert"
    save_subdir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_subdir)
    tokenizer.save_pretrained(save_subdir)

    hardware_info = {
        "device": "cuda",
        "gpu_name": gpu_name,
        "gpu_vram_gb": round(vram_gb, 2),
        "cuda_version": cuda_version,
        "fp16": use_fp16,
        "batch_size_used": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "oom_fallback_triggered": oom_fallback,
        "peak_gpu_memory_mb": round(peak_mem_mb, 2),
        "quick_mode": quick_mode,
        "max_length": max_length,
        "epochs": epochs,
        "learning_rate": LEARNING_RATE,
        "n_train_samples": int(len(tr_texts)),
        "n_val_samples": int(len(val_texts)),
    }

    metrics = evaluate_and_save_results(
        experiment_name=experiment_name,
        model_name="DistilBERT (distilbert-base-uncased)",
        data_version=data_version,
        y_true=test_labels_str,
        y_pred=y_pred,
        y_proba=probs,
        row_ids=test_row_ids,
        texts=raw_texts,
        results_dir=results_dir,
        train_time_sec=train_time_sec,
        inference_time_sec=inference_time_sec,
        hardware_info=hardware_info,
        epoch_history=epoch_history,
    )

    # Explicitly release GPU allocations between experiments.
    del model, train_dataset, val_dataset, test_dataset
    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"[{experiment_name}] Completed. Train={train_time_sec:.2f}s | "
        f"Infer={inference_time_sec:.2f}s | Peak VRAM={peak_mem_mb:.1f} MB"
    )
    return metrics


# --- Block 6: Standalone CLI entrypoint ---
def main() -> None:
    """Parse CLI flags and run dirty DistilBERT fine-tuning."""
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT on dirty Tweets.")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke-test subset.")
    parser.add_argument("--no-fp16", action="store_true", help="Disable mixed precision FP16.")
    args = parser.parse_args()

    dirty_train = PROJECT_ROOT / "01_dirty_pipeline" / "data" / "dirty_train.csv"
    dirty_test = PROJECT_ROOT / "01_dirty_pipeline" / "data" / "dirty_test.csv"
    if not dirty_train.exists() or not dirty_test.exists():
        build_dirty_datasets()

    run_distilbert_experiment(
        experiment_name="distilbert_dirty",
        data_version="Dirty (Raw)",
        train_csv=dirty_train,
        test_csv=dirty_test,
        text_col="text",
        model_dir=PROJECT_ROOT / "01_dirty_pipeline" / "models",
        results_dir=PROJECT_ROOT / "01_dirty_pipeline" / "results" / "distilbert",
        use_fp16=not args.no_fp16 if args.no_fp16 else USE_FP16,
        quick_mode=args.quick or QUICK_MODE,
    )


if __name__ == "__main__":
    main()
