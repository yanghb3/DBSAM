import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch.cuda.amp import GradScaler, autocast

from liver_predict.utils.run_utils import PROJECT_DIR

from liver_predict.config import Config
from liver_predict.data import load_data
from liver_predict.baselines.clam import CLAM_MB, CLAM_SB


def _resolve_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


def _suffix_dir(path, suffix="_clam"):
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
            "Please keep them consistent before training CLAM."
        )
    return list(class_names)


def _build_model(args, device):
    model_cls = CLAM_MB if args.NUM_CLASSES > 2 else CLAM_SB
    model = model_cls(
        gate=True,
        size_arg="small",
        dropout=0.25,
        k_sample=8,
        n_classes=args.NUM_CLASSES,
        instance_loss_fn=nn.CrossEntropyLoss(),
        subtyping=args.NUM_CLASSES > 2,
        embed_dim=args.INPUT_DIM,
    ).to(device)
    return model


def _resolve_resume_path(args, save_dir):
    resume_path = getattr(args, "RESUME_CLAM", None)
    if resume_path:
        resume_path = _resolve_path(resume_path)
        return resume_path if os.path.exists(resume_path) else None
    default_path = os.path.join(save_dir, "best_model_clam.pth")
    return default_path if os.path.exists(default_path) else None


def _check_label_range(labels, num_classes):
    label_min = int(labels.min().item())
    label_max = int(labels.max().item())
    if label_min < 0 or label_max >= num_classes:
        raise ValueError(
            f"Label out of range for CLAM: min={label_min}, max={label_max}, num_classes={num_classes}"
        )


def evaluate(model, loader, device):
    model.eval()
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            labels = data.label.view(-1)
            _check_label_range(labels, model.n_classes)

            with autocast(enabled=device.type == "cuda"):
                logits, y_prob, y_hat, _, _ = model(data.x, label=labels, instance_eval=False)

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

    train_loader = load_data(
        root_dir=os.path.join(args.DATA_ROOT, args.TRAIN_DIR),
        device=device,
        feature_extractor_type=args.FEATURE_EXTRACTOR,
        type="train",
        batch_size=1,
        use_aux_label=False,
    )
    val_loader = load_data(
        root_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
        device=device,
        feature_extractor_type=args.FEATURE_EXTRACTOR,
        type="val",
        batch_size=1,
        use_aux_label=False,
    )

    model = _build_model(args, device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scaler = GradScaler(enabled=device.type == "cuda")
    inst_loss_weight = float(getattr(args, "CLAM_INSTANCE_LOSS_WEIGHT", 0.3))

    start_epoch = 0
    best_acc = 0.0
    resume_path = _resolve_resume_path(args, save_dir)
    if resume_path:
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_acc = float(checkpoint.get("best_acc", 0.0))
        print(f"Resuming CLAM training from {resume_path}", flush=True)

    print("Starting CLAM training...", flush=True)
    for epoch in range(start_epoch, args.EPOCHS):
        model.train()
        epoch_losses = []
        epoch_labels = []
        epoch_preds = []

        for data in train_loader:
            data = data.to(device)
            labels = data.label.view(-1)
            _check_label_range(labels, args.NUM_CLASSES)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                logits, y_prob, y_hat, _, results_dict = model(
                    data.x,
                    label=labels,
                    instance_eval=True,
                )
                bag_loss = criterion(logits, labels)
                inst_loss = results_dict.get("instance_loss", torch.tensor(0.0, device=device))
                loss = bag_loss + inst_loss_weight * inst_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(float(loss.detach().cpu().item()))
            epoch_labels.extend(labels.cpu().numpy())
            epoch_preds.extend(y_hat.view(-1).detach().cpu().numpy())

        train_acc = accuracy_score(epoch_labels, epoch_preds)
        train_prec, train_rec, train_f1, _ = precision_recall_fscore_support(
            epoch_labels, epoch_preds, average="weighted", zero_division=0
        )
        val_acc, val_prec, val_rec, val_f1 = evaluate(model, val_loader, device)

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
            "best_acc": best_acc,
            "model_name": "clam",
        }
        torch.save(checkpoint, os.path.join(save_dir, "last_model_clam.pth"))

        if val_acc > best_acc:
            best_acc = val_acc
            checkpoint["best_acc"] = best_acc
            torch.save(checkpoint, os.path.join(save_dir, "best_model_clam.pth"))
            print(f"Saved new best CLAM model with val acc {best_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()


