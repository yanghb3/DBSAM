import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.cuda.amp import GradScaler, autocast

from liver_predict.utils.run_utils import PROJECT_DIR

from liver_predict.config import Config
from liver_predict.data import load_paired_data
from liver_predict.baselines.dsmil import DualMagnificationDSMIL


def _resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


def _suffix_dir(path, suffix="_dsmil"):
    path = _resolve_path(path)
    base = os.path.basename(path)
    parent = os.path.dirname(path)
    if base.endswith(suffix):
        return path
    return os.path.join(parent, f"{base}{suffix}")


def _class_names(args):
    class_names = getattr(args, "CLASSNAME", getattr(args, "CLASS_NAMES", None))
    if class_names is None:
        return [str(i) for i in range(args.NUM_CLASSES)]
    if len(class_names) != args.NUM_CLASSES:
        raise ValueError(
            f"NUM_CLASSES={args.NUM_CLASSES} but len(CLASSNAME)={len(class_names)}. "
            "Please keep them consistent before training DSMIL."
        )
    return list(class_names)


def _as_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _check_label_range(labels, num_classes):
    label_min = int(labels.min().item())
    label_max = int(labels.max().item())
    if label_min < 0 or label_max >= num_classes:
        raise ValueError(
            f"Label out of range for DSMIL: min={label_min}, max={label_max}, num_classes={num_classes}"
        )


def _labels_to_one_hot(labels, num_classes):
    return F.one_hot(labels.view(-1), num_classes=num_classes).float()


def _valid_mag6(data_mag6):
    return data_mag6 is not None and hasattr(data_mag6, "x") and data_mag6.x.numel() > 0 and not torch.all(data_mag6.x == 0)


def dropout_patches(feats, keep_ratio):
    keep_ratio = float(max(0.0, min(1.0, keep_ratio)))
    if feats.size(0) <= 1 or keep_ratio >= 1.0:
        return feats
    keep_count = max(1, int(math.ceil(feats.size(0) * keep_ratio)))
    indices = torch.randperm(feats.size(0), device=feats.device)[:keep_count]
    return torch.index_select(feats, dim=0, index=indices)


def apply_sparse_init(module):
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.orthogonal_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)


def _build_model(args, device):
    model = DualMagnificationDSMIL(
        input_dim=args.INPUT_DIM,
        n_classes=args.NUM_CLASSES,
        tree_fusion=str(getattr(args, "DSMIL_TREE_FUSION", "cat")).lower(),
        dropout_v=float(getattr(args, "DSMIL_DROPOUT_NODE", 0.0)),
        nonlinear=_as_bool(getattr(args, "DSMIL_NON_LINEARITY", True), default=True),
        passing_v=_as_bool(getattr(args, "DSMIL_PASSING_V", False), default=False),
        fusion_alpha=float(getattr(args, "DSMIL_FUSION_ALPHA", 0.25)),
        primary_mag=str(getattr(args, "DSMIL_PRIMARY_MAG", "mag6")).lower(),
        average_scores=_as_bool(getattr(args, "DSMIL_AVERAGE", False), default=False),
    ).to(device)
    model.apply(apply_sparse_init)
    return model


def _resolve_resume_path(args, save_dir):
    resume_path = getattr(args, "RESUME_DSMIL", None)
    if resume_path:
        resume_path = _resolve_path(resume_path)
        return resume_path if os.path.exists(resume_path) else None
    default_path = os.path.join(save_dir, "best_model_dsmil.pth")
    return default_path if os.path.exists(default_path) else None


def evaluate(model, loader_mag1, loader_mag6, device, num_classes):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for data_mag1, data_mag6 in zip(loader_mag1, loader_mag6):
            data_mag1 = data_mag1.to(device)
            labels = data_mag1.label.view(-1)
            _check_label_range(labels, num_classes)

            if _valid_mag6(data_mag6):
                data_mag6 = data_mag6.to(device)
            else:
                data_mag6 = None

            with autocast(enabled=device.type == "cuda"):
                _, _, _, y_hat, _ = model(data_mag1, data_mag6)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(y_hat.view(-1).cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="weighted", zero_division=0
    )
    return acc, prec, rec, f1


def main():
    args = Config()
    _class_names(args)
    device = args.DEVICE

    save_dir = _suffix_dir(args.SAVE_DIR)
    os.makedirs(save_dir, exist_ok=True)

    train_loader_mag1, train_loader_mag6 = load_paired_data(
        train_dir=os.path.join(args.DATA_ROOT, args.TRAIN_DIR),
        train6_dir=os.path.join(args.DATA_ROOT, args.TRAIN6_DIR),
        device=device,
        feature_extractor_type=args.FEATURE_EXTRACTOR,
        type="train",
        batch_size=1,
        handle_missing="use_single",
        use_aux_label=False,
    )
    val_loader_mag1, val_loader_mag6 = load_paired_data(
        train_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
        train6_dir=os.path.join(args.DATA_ROOT, args.VAL6_DIR),
        device=device,
        feature_extractor_type=args.FEATURE_EXTRACTOR,
        type="val",
        batch_size=1,
        handle_missing="use_single",
        use_aux_label=False,
    )

    model = _build_model(args, device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=float(getattr(args, "DSMIL_LR", 2e-4)),
        betas=(0.5, 0.9),
        weight_decay=float(getattr(args, "DSMIL_WEIGHT_DECAY", 1e-3)),
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(int(args.EPOCHS), 1),
        eta_min=float(getattr(args, "DSMIL_MIN_LR", 5e-6)),
    )
    scaler = GradScaler(enabled=device.type == "cuda")
    patch_keep_ratio = 1.0 - float(getattr(args, "DSMIL_DROPOUT_PATCH", 0.0))
    bag_loss_weight = float(getattr(args, "DSMIL_BAG_LOSS_WEIGHT", 0.5))
    instance_loss_weight = float(getattr(args, "DSMIL_INSTANCE_LOSS_WEIGHT", 0.5))

    start_epoch = 0
    best_acc = 0.0
    resume_path = _resolve_resume_path(args, save_dir)
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_acc = float(checkpoint.get("best_acc", 0.0))
        print(f"Resuming DSMIL training from {resume_path}", flush=True)

    print("Starting DSMIL training...", flush=True)
    for epoch in range(start_epoch, args.EPOCHS):
        model.train()
        epoch_losses = []
        epoch_labels = []
        epoch_preds = []

        for data_mag1, data_mag6 in zip(train_loader_mag1, train_loader_mag6):
            data_mag1 = data_mag1.to(device)
            labels = data_mag1.label.view(-1)
            _check_label_range(labels, args.NUM_CLASSES)

            if _valid_mag6(data_mag6):
                data_mag6 = data_mag6.to(device)
            else:
                data_mag6 = None

            if patch_keep_ratio < 1.0:
                data_mag1.x = dropout_patches(data_mag1.x, patch_keep_ratio)
                if data_mag6 is not None:
                    data_mag6.x = dropout_patches(data_mag6.x, patch_keep_ratio)

            targets = _labels_to_one_hot(labels, args.NUM_CLASSES)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                _, bag_logits, _, y_hat, results_dict = model(data_mag1, data_mag6)
                bag_loss = criterion(bag_logits, targets)
                max_loss = criterion(results_dict["max_prediction"], targets)
                loss = bag_loss_weight * bag_loss + instance_loss_weight * max_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(float(loss.detach().cpu().item()))
            epoch_labels.extend(labels.cpu().numpy())
            epoch_preds.extend(y_hat.view(-1).detach().cpu().numpy())

        scheduler.step()

        train_acc = accuracy_score(epoch_labels, epoch_preds)
        train_prec, train_rec, train_f1, _ = precision_recall_fscore_support(
            epoch_labels, epoch_preds, average="weighted", zero_division=0
        )
        val_acc, val_prec, val_rec, val_f1 = evaluate(
            model,
            val_loader_mag1,
            val_loader_mag6,
            device,
            args.NUM_CLASSES,
        )

        print(
            f"Epoch [{epoch + 1}/{args.EPOCHS}] "
            f"Loss: {np.mean(epoch_losses):.4f} "
            f"Train Acc: {train_acc:.4f} Train Prec: {train_prec:.4f} "
            f"Train Rec: {train_rec:.4f} Train F1: {train_f1:.4f} "
            f"Val Acc: {val_acc:.4f} Val Prec: {val_prec:.4f} "
            f"Val Rec: {val_rec:.4f} Val F1: {val_f1:.4f}",
            flush=True,
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_acc": best_acc,
            "model_name": "dsmil",
        }
        torch.save(checkpoint, os.path.join(save_dir, "last_model_dsmil.pth"))

        if val_acc > best_acc:
            best_acc = val_acc
            checkpoint["best_acc"] = best_acc
            torch.save(checkpoint, os.path.join(save_dir, "best_model_dsmil.pth"))
            print(f"Saved new best DSMIL model with val acc {best_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()


