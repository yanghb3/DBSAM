import argparse
import os
import csv
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from liver_predict.data import load_paired_data, load_data
from liver_predict.cli.eval import run_evaluation
from liver_predict.model import WSIDualMagnificationModel, WSIModel
from liver_predict.utils.run_utils import create_run, resolve_project_path, write_run_metadata
from liver_predict.utils.visualization import ( 
    plot_roc_curve,
    plot_pr_curve,
    print_confusion_matrix,
    plot_dim_reduction,
)


PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _resolve_output_dir(path):
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_DIR, path)


def _append_attention_records(records, data, gnn_attn, trans_attn, mag_tag):
    if gnn_attn is None or trans_attn is None:
        return
    if hasattr(gnn_attn, "detach"):
        gnn_scores = gnn_attn.detach().cpu().numpy()
    else:
        gnn_scores = np.asarray(gnn_attn)
    if hasattr(trans_attn, "detach"):
        trans_scores = trans_attn.detach().cpu().numpy()
    else:
        trans_scores = np.asarray(trans_attn)

    if gnn_scores.ndim == 2 and gnn_scores.shape[1] > 1:
        gnn_scores = gnn_scores.mean(axis=1, keepdims=True)
    if trans_scores.ndim == 2 and trans_scores.shape[1] > 1:
        trans_scores = trans_scores.mean(axis=1, keepdims=True)

    gnn_scores = gnn_scores.reshape(-1)
    trans_scores = trans_scores.reshape(-1)

    if hasattr(data, "raw_pos") and data.raw_pos is not None:
        coords = data.raw_pos.detach().cpu().numpy()
    else:
        coords = data.pos.detach().cpu().numpy()

    if hasattr(data, "batch"):
        batch = data.batch.detach().cpu().numpy()
    else:
        batch = np.zeros(len(gnn_scores), dtype=int)

    wsi_dirs = data.wsi_dir if hasattr(data, "wsi_dir") else None

    for idx in range(len(gnn_scores)):
        graph_idx = int(batch[idx]) if batch is not None else 0
        if isinstance(wsi_dirs, (list, tuple)):
            wsi_dir = wsi_dirs[graph_idx]
        else:
            wsi_dir = wsi_dirs
        records.append({
            "wsi_dir": wsi_dir,
            "mag": mag_tag,
            "graph_index": graph_idx,
            "node_index": idx,
            "x": float(coords[idx, 0]),
            "y": float(coords[idx, 1]),
            "gnn_attn": float(gnn_scores[idx]),
            "trans_attn": float(trans_scores[idx]),
        })


def _save_attention_csv(records, output_path):
    if not records:
        return
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fieldnames = [
        "wsi_dir",
        "mag",
        "graph_index",
        "node_index",
        "x",
        "y",
        "gnn_attn",
        "trans_attn",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _extract_sample_wsi_dirs(data, batch_size):
    wsi_dirs = getattr(data, "wsi_dir", None)
    if isinstance(wsi_dirs, (list, tuple)):
        names = [str(item) for item in wsi_dirs]
        if len(names) >= batch_size:
            return names[:batch_size]
        if len(names) == 1:
            return names * batch_size
        return names + [names[-1]] * max(0, batch_size - len(names))
    if wsi_dirs is None:
        return [None] * batch_size
    return [str(wsi_dirs)] * batch_size


def _append_cross_attention_records(records, data, cross_attn_info):
    if not cross_attn_info:
        return
    gnn_from_trans = cross_attn_info.get("gnn_from_trans")
    trans_from_gnn = cross_attn_info.get("trans_from_gnn")
    if gnn_from_trans is None or trans_from_gnn is None:
        return

    if hasattr(gnn_from_trans, "detach"):
        gnn_from_trans = gnn_from_trans.detach().cpu().numpy()
    else:
        gnn_from_trans = np.asarray(gnn_from_trans)
    if hasattr(trans_from_gnn, "detach"):
        trans_from_gnn = trans_from_gnn.detach().cpu().numpy()
    else:
        trans_from_gnn = np.asarray(trans_from_gnn)

    batch_size = int(gnn_from_trans.shape[0])
    wsi_dirs = _extract_sample_wsi_dirs(data, batch_size)

    for graph_idx in range(batch_size):
        for direction, matrix in (
            ("gnn_from_trans", gnn_from_trans[graph_idx]),
            ("trans_from_gnn", trans_from_gnn[graph_idx]),
        ):
            row = {
                "wsi_dir": wsi_dirs[graph_idx],
                "graph_index": graph_idx,
                "direction": direction,
                "num_query_tokens": int(matrix.shape[0]),
                "num_key_tokens": int(matrix.shape[1]),
                "attention_matrix_json": json.dumps(matrix.tolist(), ensure_ascii=False),
            }
            for query_idx in range(matrix.shape[0]):
                for key_idx in range(matrix.shape[1]):
                    row[f"attn_q{query_idx}_k{key_idx}"] = float(matrix[query_idx, key_idx])
            records.append(row)


def _save_cross_attention_csv(records, output_path):
    if not records:
        return
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fieldnames = list(records[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def _append_history_row(csv_path, row):
    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


try:
    from liver_predict.config import Config
except Exception:
    class Config:
        def __init__(self):
            self.DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.RUNS_ROOT = 'runs'
            self.RUN_NAME = ''
            self.RUN_ID = ''
            self.RUN_DIR = ''
            self.SAVE_DIR = 'checkpoints'
            self.DATA_ROOT = 'data'
            self.TRAIN_DIR = 'train'
            self.TRAIN6_DIR = 'train6'
            self.VAL_DIR = 'val'
            self.VAL6_DIR = 'val6'
            self.FEATURE_EXTRACTOR = 'uni2'
            self.BATCH_SIZE = 8
            self.MODEL_TYPE = 'dual'
            self.INPUT_DIM = 1536
            self.PE_DIM = 64
            self.HIDDEN_DIM = 64
            self.HEADS = 2
            self.NUM_CLASSES = 3
            self.NUM_HEADS = 2
            self.FUSION_TYPE = 'concat'
            self.USE_GRAPH_CROSS_ATTENTION = True
            self.CROSS_ATTENTION_TOKENS = 4
            self.CROSS_ATTENTION_HEADS = 4
            self.EPOCHS = 50
            self.RESUME = ''
            self.USE_AUX_TASK = True
            self.AUX_NUM_CLASSES = 4
            self.USE_AUX_LABEL = True
            self.CLASS_NAMES = [str(i) for i in range(self.NUM_CLASSES)]
            self.EVAL_TSNE = True
            self.SAVE_ATTENTION = True
            self.ATTENTION_CSV_DIR = 'result_visualization'
            self.TEMPERATURE_PATH = ''


def _build_optimizer(model, args):
    gnn_lr = getattr(args, 'GNN_LR', 5e-4)
    transformer_lr = getattr(args, 'TRANSFORMER_LR', 1e-4)
    head_lr = getattr(args, 'HEAD_LR', gnn_lr)
    weight_decay = getattr(args, 'WEIGHT_DECAY', 1e-4)
    param_groups = []

    def add_group(modules, lr):
        params = []
        for module in modules:
            if module is None:
                continue
            params.extend([param for param in module.parameters() if param.requires_grad])
        if params:
            param_groups.append({'params': params, 'lr': lr})

    if args.MODEL_TYPE == 'dual':
        add_group([model.mag1_gnn_branch, model.mag6_gnn_branch], gnn_lr)
        add_group([model.mag1_transformer_branch, model.mag6_transformer_branch], transformer_lr)
        add_group(
            [
                model.pe_encoder,
                model.gnn_pool,
                model.gnn_linear,
                model.trans_pool,
                model.dual_fusion,
                model.graph_cross_attention,
                model.classifier,
            ],
            head_lr
        )
        add_group([model.aux_task], head_lr)
    else:
        add_group([model.gnn_branch], gnn_lr)
        add_group([model.transformer_branch], transformer_lr)
        add_group(
            [
                model.pe_encoder,
                model.gnn_pool,
                model.gnn_linear,
                model.trans_pool,
                model.graph_cross_attention,
                model.classifier,
            ],
            head_lr
        )
        add_group([model.aux_task], head_lr)

    covered_param_ids = {
        id(param)
        for group in param_groups
        for param in group['params']
    }
    missing = [
        name for name, param in model.named_parameters()
        if param.requires_grad and id(param) not in covered_param_ids
    ]
    if missing:
        raise ValueError(f"Optimizer is missing trainable parameters: {missing}")

    return optim.AdamW(param_groups, weight_decay=weight_decay)


def evaluate_model(model, data_loader_mag1, data_loader_mag6, device, model_type='dual',
                   generate_tsne=False, tsne_save_dir='result_visualization', tsne_tag='val',
                   save_attention=False, attention_csv_path=None, cross_attention_csv_path=None,
                   class_names=None):
    """
    Evaluate model performance
    """
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []
    all_features = []
    attention_records = []
    cross_attention_records = []

    try:
        with torch.no_grad():
            if model_type == 'dual':
                for data_mag1, data_mag6 in zip(data_loader_mag1, data_loader_mag6):
                    data_mag1 = data_mag1.to(device)

                    with autocast():
                        # 妫€鏌ata_mag6鏄惁鏈夋晥锛堥€氳繃妫€鏌ョ壒寰佹槸鍚﹀叏涓?鏉ュ垽鏂級
                        if data_mag6 is not None and not torch.all(data_mag6.x == 0):
                            data_mag6 = data_mag6.to(device)
                            outputs = model(data_mag1, data_mag6, return_attention=save_attention)
                        else:
                            outputs = model(data_mag1, None, return_attention=save_attention)
                        if save_attention:
                            logits, _, fused_gnn, fused_trans, attn_info = outputs
                        else:
                            logits, _, fused_gnn, fused_trans = outputs

                    probs = torch.softmax(logits, dim=1)
                    preds = torch.argmax(probs, dim=1)

                    all_labels.extend(data_mag1.label.view(-1).cpu().numpy())
                    all_preds.extend(preds.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                    all_features.append(torch.cat([fused_gnn, fused_trans], dim=1).detach().cpu().numpy())
                    if save_attention and attn_info is not None:
                        _append_attention_records(
                            attention_records,
                            data_mag1,
                            attn_info["mag1"]["gnn"],
                            attn_info["mag1"]["trans"],
                            "mag1"
                        )
                        if "mag6" in attn_info and data_mag6 is not None and not torch.all(data_mag6.x == 0):
                            _append_attention_records(
                                attention_records,
                                data_mag6,
                                attn_info["mag6"]["gnn"],
                                attn_info["mag6"]["trans"],
                                "mag6"
                            )
                        if "cross" in attn_info:
                            _append_cross_attention_records(
                                cross_attention_records,
                                data_mag1,
                                attn_info["cross"],
                            )
            else:
                for data in data_loader_mag1:
                    data = data.to(device)

                    with autocast():
                        outputs = model(data, return_attention=save_attention)
                        if save_attention:
                            logits, _, gnn_global, trans_global, attn_info = outputs
                        else:
                            logits, _, gnn_global, trans_global = outputs

                    probs = torch.softmax(logits, dim=1)
                    preds = torch.argmax(probs, dim=1)

                    all_labels.extend(data.label.view(-1).cpu().numpy())
                    all_preds.extend(preds.cpu().numpy())
                    all_probs.extend(probs.cpu().numpy())
                    all_features.append(torch.cat([gnn_global, trans_global], dim=1).detach().cpu().numpy())
                    if save_attention and attn_info is not None:
                        _append_attention_records(
                            attention_records,
                            data,
                            attn_info["gnn"],
                            attn_info["trans"],
                            "mag1"
                        )
                        if "cross" in attn_info:
                            _append_cross_attention_records(
                                cross_attention_records,
                                data,
                                attn_info["cross"],
                            )

        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')

        if generate_tsne and all_features:
            features = np.concatenate(all_features, axis=0)
            plot_dim_reduction(
                features,
                labels=np.array(all_labels),
                method='tsne',
                n_components=2,
                class_names=class_names,
                type=tsne_tag,
                save_dir=tsne_save_dir
            )
            plot_dim_reduction(
                features,
                labels=np.array(all_labels),
                method='tsne',
                n_components=3,
                class_names=class_names,
                type=tsne_tag,
                save_dir=tsne_save_dir
            )

        if save_attention:
            if attention_csv_path is None:
                attention_csv_path = os.path.join(tsne_save_dir, f"{tsne_tag}_attention_scores.csv")
            _save_attention_csv(attention_records, attention_csv_path)
            if cross_attention_csv_path is None:
                cross_attention_csv_path = os.path.join(
                    tsne_save_dir,
                    f"{tsne_tag}_graph_cross_attention.csv"
                )
            _save_cross_attention_csv(cross_attention_records, cross_attention_csv_path)

        return accuracy, precision, recall, f1, all_labels, all_preds, all_probs

    except Exception as e:
        print(f"Error during evaluation: {str(e)}", flush= True)
        # 杩斿洖榛樿鍊间互閬垮厤绋嬪簭宕╂簝
        return 0.0, 0.0, 0.0, 0.0, [], [], []


def train_model(run_eval=True):
    # Load configuration
    args = Config()
    run_paths = create_run(args, run_name=getattr(args, "RUN_NAME", ""))
    write_run_metadata(args, run_paths["run_dir"], extra={"script": "train.py"})
    use_aux_task = getattr(args, 'USE_AUX_TASK', True)
    aux_num_classes = getattr(args, 'AUX_NUM_CLASSES', 4)
    use_aux_label = getattr(args, 'USE_AUX_LABEL', use_aux_task)
    num_classes = args.NUM_CLASSES
    class_names = getattr(args, 'CLASS_NAMES', [str(i) for i in range(num_classes)])
    eval_tsne = getattr(args, 'EVAL_TSNE', True)
    save_attention = getattr(args, 'SAVE_ATTENTION', True)
    attention_csv_dir = _resolve_output_dir(getattr(args, 'ATTENTION_CSV_DIR', 'result_visualization'))
    history_csv_path = os.path.join(args.RUN_DIR, "training_metrics.csv")

    # Device configuration
    device = args.DEVICE
    print(f"Using device: {device}", flush= True)
    print(f"Run directory: {args.RUN_DIR}", flush=True)

    # Create save directory
    os.makedirs(args.SAVE_DIR, exist_ok=True)

    # Load data
    print("Loading training data...", flush=True)
    if args.MODEL_TYPE == 'dual':
        train_loader_mag1, train_loader_mag6 = load_paired_data(
            train_dir=os.path.join(args.DATA_ROOT, args.TRAIN_DIR),
            train6_dir=os.path.join(args.DATA_ROOT, args.TRAIN6_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type='train',
            batch_size=args.BATCH_SIZE,
            handle_missing='use_single',  # 澶勭悊缂哄け鏁版嵁鐨勬柊鍙傛暟
            use_aux_label=use_aux_label
        )

        val_loader_mag1, val_loader_mag6 = load_paired_data(
            train_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
            train6_dir=os.path.join(args.DATA_ROOT, args.VAL6_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type='val',
            batch_size=args.BATCH_SIZE,
            handle_missing='use_single',  # 澶勭悊缂哄け鏁版嵁鐨勬柊鍙傛暟
            use_aux_label=use_aux_label
        )
    else:
        train_loader_mag1 = load_data(
            root_dir=os.path.join(args.DATA_ROOT, args.TRAIN_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type='train',
            batch_size=args.BATCH_SIZE,
            use_aux_label=use_aux_label
        )

        val_loader_mag1 = load_data(
            root_dir=os.path.join(args.DATA_ROOT, args.VAL_DIR),
            device=device,
            feature_extractor_type=args.FEATURE_EXTRACTOR,
            type='val',
            batch_size=args.BATCH_SIZE,
            use_aux_label=use_aux_label
        )
        train_loader_mag6 = None
        val_loader_mag6 = None

    # Initialize model
    print("Initializing model...", flush=True)
    if args.MODEL_TYPE == 'dual':
        model = WSIDualMagnificationModel(
            input_dim=args.INPUT_DIM,
            pe_dim=args.PE_DIM,
            hidden_dim=args.HIDDEN_DIM,
            heads=args.HEADS,
            num_classes=args.NUM_CLASSES,
            num_heads=args.NUM_HEADS,
            fusion_type=args.FUSION_TYPE,
            use_aux_task=use_aux_task,
            aux_num_classes=aux_num_classes,
            use_graph_cross_attention=getattr(args, "USE_GRAPH_CROSS_ATTENTION", True),
            cross_attention_tokens=getattr(args, "CROSS_ATTENTION_TOKENS", 4),
            cross_attention_heads=getattr(args, "CROSS_ATTENTION_HEADS", 4),
        ).to(device)
    else:
        model = WSIModel(
            input_dim=args.INPUT_DIM,
            pe_dim=args.PE_DIM,
            hidden_dim=args.HIDDEN_DIM,
            heads=args.HEADS,
            num_classes=args.NUM_CLASSES,
            num_heads=args.NUM_HEADS,
            use_aux_task=use_aux_task,
            aux_num_classes=aux_num_classes,
            use_graph_cross_attention=getattr(args, "USE_GRAPH_CROSS_ATTENTION", True),
            cross_attention_tokens=getattr(args, "CROSS_ATTENTION_TOKENS", 4),
            cross_attention_heads=getattr(args, "CROSS_ATTENTION_HEADS", 4),
        ).to(device)

    # Loss and optimizer (cover the full model and use lighter regularization)
    main_criterion = nn.CrossEntropyLoss()
    aux_criterion = nn.BCEWithLogitsLoss() if use_aux_task else None
    optimizer = _build_optimizer(model, args)
    # Keep the previous partial parameter groups as an inert reference only.
    _legacy_optimizer_definition = """
        {'params': model.mag1_gnn_branch.parameters(), 'lr': 5e-4},  # GAT鍒嗘敮
        {'params': model.mag1_transformer_branch.parameters(), 'lr': 1e-4},  # Transformer鍒嗘敮
        {'params': model.mag6_gnn_branch.parameters(), 'lr': 5e-4},  # GAT鍒嗘敮(6鍊?
        {'params': model.mag6_transformer_branch.parameters(), 'lr': 1e-4}  # Transformer鍒嗘敮(6鍊?
    ]) if args.MODEL_TYPE == 'dual' else torch.optim.AdamW([
        {'params': model.gnn_branch.parameters(), 'lr': 5e-4},  # GAT鍒嗘敮
        {'params': model.transformer_branch.parameters(), 'lr': 1e-4}  # Transformer鍒嗘敮
    ])"""

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.EPOCHS)
    scaler = GradScaler()

    # Resume from checkpoint
    start_epoch = 0
    best_acc = float("-inf")
    resume_path = resolve_project_path(getattr(args, "RESUME", ""))
    if resume_path is not None and resume_path.exists():
        print(f"Resuming from checkpoint: {resume_path}", flush=True)
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer_state_dict = checkpoint.get('optimizer_state_dict')
        if optimizer_state_dict is not None:
            try:
                optimizer.load_state_dict(optimizer_state_dict)
            except ValueError as exc:
                print(
                    f"Warning: could not load optimizer state from checkpoint; using fresh optimizer. {exc}",
                    flush=True
                )
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint.get('best_acc', float("-inf"))

    # Training loop
    print("Starting training...", flush= True)
    for epoch in range(start_epoch, args.EPOCHS):
        model.train()
        total_loss = 0
        num_batches = 0

        if args.MODEL_TYPE == 'dual':
            train_zip = zip(train_loader_mag1, train_loader_mag6)
            train_length = min(len(train_loader_mag1), len(train_loader_mag6))
        else:
            train_zip = train_loader_mag1
            train_length = len(train_loader_mag1)

        # Training batches
        for batch_idx, batch in enumerate(train_zip):
            optimizer.zero_grad()

            # 娣诲姞棰濆鐨勫畨鍏ㄦ鏌?
            try:
                if args.MODEL_TYPE == 'dual':
                    data_mag1, data_mag6 = batch
                    data_mag1 = data_mag1.to(device)

                    # Forward pass with mixed precision
                    with autocast():
                        # 妫€鏌ata_mag6鏄惁鏈夋晥锛堥€氳繃妫€鏌ョ壒寰佹槸鍚﹀叏涓?鏉ュ垽鏂級
                        if data_mag6 is not None and not torch.all(data_mag6.x == 0):
                            data_mag6 = data_mag6.to(device)
                            logits, aux_logits, _, _ = model(data_mag1, data_mag6)
                        else:
                            # 澶勭悊缂哄け6鍊嶆暟鎹殑鎯呭喌
                            logits, aux_logits, _, _ = model(data_mag1, None)

                        # Process labels for main task (CrossEntropyLoss)
                        targets = data_mag1.label.view(-1).long()
                        main_loss = main_criterion(logits, targets)

                        # Process labels for auxiliary task (BCEWithLogitsLoss)
                        if aux_criterion is not None and aux_logits is not None and hasattr(data_mag1, 'aux_label'):
                            aux_targets = data_mag1.aux_label.float()
                            if aux_targets.dim() == 1:
                                aux_targets = aux_targets.view(-1, aux_logits.size(1))
                            elif aux_targets.size(1) != aux_logits.size(1):
                                aux_targets = aux_targets.view(-1, aux_logits.size(1))
                            aux_loss = aux_criterion(aux_logits, aux_targets)
                            loss = (main_loss + aux_loss) / 2
                        else:
                            loss = main_loss

                        # 妫€鏌ユ崯澶辨槸鍚︽湁鏁?
                        if torch.isnan(loss) or torch.isinf(loss):
                            print(f"Warning: NaN or Inf loss detected at batch {num_batches}", flush= True)
                            loss = torch.tensor(0.0, requires_grad=True).to(device)
                else:
                    data = batch
                    data = data.to(device)

                    # Forward pass with mixed precision
                    with autocast():
                        logits, aux_logits, _, _ = model(data)

                        # Process labels for main task (CrossEntropyLoss)
                        targets = data.label.view(-1).long()
                        main_loss = main_criterion(logits, targets)

                        # Process labels for auxiliary task (BCEWithLogitsLoss)
                        if aux_criterion is not None and aux_logits is not None and hasattr(data, 'aux_label'):
                            aux_targets = data.aux_label.float()
                            if aux_targets.dim() == 1:
                                aux_targets = aux_targets.view(-1, aux_logits.size(1))
                            elif aux_targets.size(1) != aux_logits.size(1):
                                aux_targets = aux_targets.view(-1, aux_logits.size(1))
                            aux_loss = aux_criterion(aux_logits, aux_targets)
                            loss = (main_loss + aux_loss) / 2
                        else:
                            loss = main_loss

                        # 妫€鏌ユ崯澶辨槸鍚︽湁鏁?
                        if torch.isnan(loss) or torch.isinf(loss):
                            print(f"Warning: NaN or Inf loss detected at batch {num_batches}", flush= True)
                            loss = torch.tensor(0.0, requires_grad=True).to(device)

                # Backward pass
                if not torch.isnan(loss) and not torch.isinf(loss) and loss > 0:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    print(f"Warning: Skipping batch {num_batches} due to invalid loss", flush= True)
                    optimizer.zero_grad()  # 纭繚娓呴櫎姊害

                total_loss += loss.item() if not torch.isnan(loss) and not torch.isinf(loss) else 0
                num_batches += 1

                if num_batches % 10 == 0:
                    print(
                        f"Epoch [{epoch + 1}/{args.EPOCHS}], Batch [{num_batches}/{train_length}], Loss: {loss.item():.4f}",
                        flush=True)

            except RuntimeError as e:
                if "negative dimension" in str(e):
                    print(f"Skipping batch {batch_idx} due to negative dimension error: {str(e)}", flush=True)
                    optimizer.zero_grad()
                    torch.cuda.empty_cache()  # 娓呯悊GPU鍐呭瓨
                    continue
                else:
                    raise e  # 閲嶆柊鎶涘嚭鍏朵粬RuntimeError

            except Exception as e:
                print(f"Unexpected error at batch {batch_idx}: {str(e)}", flush=True)
                optimizer.zero_grad()
                torch.cuda.empty_cache()  # 娓呯悊GPU鍐呭瓨
                continue

        # Validation
        print("Evaluating on validation set...", flush= True)
        try:
            if args.MODEL_TYPE == 'dual':
                val_acc, val_prec, val_rec, val_f1, val_labels, val_preds, val_probs = evaluate_model(
                    model,
                    val_loader_mag1,
                    val_loader_mag6,
                    device,
                    model_type='dual',
                    generate_tsne=False,
                    save_attention=False
                )
            else:
                val_acc, val_prec, val_rec, val_f1, val_labels, val_preds, val_probs = evaluate_model(
                    model,
                    val_loader_mag1,
                    None,
                    device,
                    model_type='single',
                    generate_tsne=False,
                    save_attention=False
                )

            # Update learning rate
            scheduler.step()

            # Print epoch stats
            avg_loss = total_loss / num_batches if num_batches > 0 else 0
            current_lr = optimizer.param_groups[0]["lr"] if optimizer.param_groups else None
            print(f"Epoch [{epoch + 1}/{args.EPOCHS}] - "
                  f"Avg Loss: {avg_loss:.4f}, "
                  f"Val Acc: {val_acc:.4f}, "
                  f"Val Prec: {val_prec:.4f}, "
                  f"Val Rec: {val_rec:.4f}, "
                  f"Val F1: {val_f1:.4f}", flush=True)

            # Save best model
            is_best = val_acc > best_acc
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_acc': best_acc,
                    'config': vars(args),
                    'run_id': args.RUN_ID,
                    'run_dir': args.RUN_DIR,
                }, os.path.join(args.SAVE_DIR, 'best_model.pth'))
                print(f"New best model saved with accuracy: {best_acc:.4f}, epoch: {epoch}", flush= True)

                # Save validation results for visualization
                plot_roc_curve(val_labels, val_probs, num_classes, class_names, 'val', save_dir=attention_csv_dir)
                plot_pr_curve(val_labels, val_probs, num_classes, class_names, 'val', save_dir=attention_csv_dir)
                if num_classes == 4:
                    print_confusion_matrix(val_labels, val_preds)
                if eval_tsne or save_attention:
                    if args.MODEL_TYPE == 'dual':
                        evaluate_model(
                            model,
                            val_loader_mag1,
                            val_loader_mag6,
                            device,
                            model_type='dual',
                            generate_tsne=eval_tsne,
                            tsne_save_dir=attention_csv_dir,
                            tsne_tag='val',
                            save_attention=save_attention,
                            attention_csv_path=os.path.join(attention_csv_dir, 'val_attention_scores.csv'),
                            cross_attention_csv_path=os.path.join(
                                attention_csv_dir,
                                'val_graph_cross_attention.csv'
                            ),
                            class_names=class_names
                        )
                    else:
                        evaluate_model(
                            model,
                            val_loader_mag1,
                            None,
                            device,
                            model_type='single',
                            generate_tsne=eval_tsne,
                            tsne_save_dir=attention_csv_dir,
                            tsne_tag='val',
                            save_attention=save_attention,
                            attention_csv_path=os.path.join(attention_csv_dir, 'val_attention_scores.csv'),
                            cross_attention_csv_path=os.path.join(
                                attention_csv_dir,
                                'val_graph_cross_attention.csv'
                            ),
                            class_names=class_names
                        )

            _append_history_row(
                history_csv_path,
                {
                    "epoch": epoch + 1,
                    "avg_loss": float(avg_loss),
                    "val_acc": float(val_acc),
                    "val_prec": float(val_prec),
                    "val_rec": float(val_rec),
                    "val_f1": float(val_f1),
                    "best_acc_so_far": float(best_acc),
                    "learning_rate": float(current_lr) if current_lr is not None else None,
                    "is_best": int(is_best),
                },
            )

            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_acc': best_acc,
                    'config': vars(args),
                    'run_id': args.RUN_ID,
                    'run_dir': args.RUN_DIR,
                }, os.path.join(args.SAVE_DIR, f'checkpoint_epoch_{epoch + 1}.pth'))

        except Exception as e:
            print(f"Error during validation: {str(e)}", flush= True)
            continue

    print("Training completed!", flush= True)
    print(f"Best validation accuracy: {best_acc:.4f}", flush= True)
    best_checkpoint_path = os.path.join(args.SAVE_DIR, 'best_model.pth')

    if run_eval:
        if not os.path.exists(best_checkpoint_path):
            raise FileNotFoundError(
                f"Training finished but best checkpoint was not found: {best_checkpoint_path}"
            )
        print(f"Starting final evaluation using checkpoint: {best_checkpoint_path}", flush=True)
        run_evaluation(config=args, checkpoint_path=best_checkpoint_path)

    return {
        "run_dir": args.RUN_DIR,
        "best_checkpoint": best_checkpoint_path,
        "best_acc": float(best_acc),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the model and optionally run evaluation.")
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Only train the model and skip the automatic final evaluation.",
    )
    args_cli = parser.parse_args(argv)
    train_model(run_eval=not args_cli.skip_eval)


if __name__ == '__main__':
    main()



