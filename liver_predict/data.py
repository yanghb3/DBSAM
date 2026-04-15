import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch_geometric.data import Data, DataLoader
from torchvision import transforms
from tqdm import tqdm

import liver_predict.config as project_config

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURE_CACHE_VERSION = "v3"
FEATURE_EXTRACT_BATCH_SIZE = 64
FEATURE_PREPROCESS_WORKERS = min(8, os.cpu_count() or 1)


def _normalize_split(split):
    split = str(split or "eval").lower()
    if split in {"train", "training"}:
        return "train"
    if split in {"val", "valid", "validation", "eval", "test", "testing", "inference", "infer", "demo"}:
        return "eval"
    return "eval"


def _build_transform(split, model="resnet", image_size=256):
    model = str(model or "resnet").lower()
    image_size = int(image_size)
    if model == "uni2":
        mean = getattr(project_config, "UNI2_IMAGE_MEAN", (0.485, 0.456, 0.406))
        std = getattr(project_config, "UNI2_IMAGE_STD", (0.229, 0.224, 0.225))
    else:
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)

    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _parse_tile_coordinates(fname):
    x = int(fname.split("_")[2].split(".")[0])
    y = int(fname.split("_")[1])
    return x, y


def _build_aux_label(label):
    mapping = {
        0: [0, 0, 0, 1],  # NAFLD
        1: [0, 0, 1, 0],  # AIH
        2: [0, 1, 1, 0],  # OS
        3: [0, 1, 0, 0],  # PBC
        4: [1, 0, 0, 0],  # DILI
    }
    values = mapping.get(label)
    if values is None:
        return None
    return torch.tensor(values, dtype=torch.float32).unsqueeze(0)


class FeatureExtractor(nn.Module):
    def __init__(self, model="uni2", device="cuda", split="eval"):
        super().__init__()
        self.model = str(model or "uni2").lower()
        self.device = device
        self.split = _normalize_split(split)
        self.cache_tag = f"{self.model}_{self.split}_{FEATURE_CACHE_VERSION}"

        if self.model == "uni2":
            self.feature_extractor, image_size = self._build_uni2_extractor()
            self.transform = _build_transform(self.split, model=self.model, image_size=image_size)
        else:
            self.transform = _build_transform(self.split, model=self.model)
            self.feature_extractor = self._build_standard_extractor(self.model)

        self.feature_extractor = self.feature_extractor.eval().to(device)

    def _build_standard_extractor(self, model):
        if model == "resnet":
            from torchvision.models import resnet50

            base_model = resnet50(pretrained=True)
        elif model == "retccl":
            from liver_predict.backbones.retccl import resnet50

            base_model = resnet50(num_classes=3, mlp=False, two_branch=False, normlinear=True)
            base_model.fc = nn.Identity()
            for param in base_model.parameters():
                param.requires_grad = False
            retccl_path = os.path.join(PROJECT_DIR, "retccl.pth")
            base_model.load_state_dict(
                torch.load(retccl_path, map_location="cpu", weights_only=True),
                strict=False,
            )
        else:
            raise ValueError(f"Unsupported feature extractor: {model}")

        return nn.Sequential(*list(base_model.children())[:-1])

    def _build_uni2_extractor(self):
        try:
            import timm
            from timm.layers import SwiGLUPacked
        except ImportError as exc:
            raise ImportError(
                "UNI2 feature extraction requires `timm`. Install it before using FEATURE_EXTRACTOR='uni2'."
            ) from exc

        image_size = int(getattr(project_config, "UNI2_IMAGE_SIZE", 224))
        embed_dim = int(getattr(project_config, "UNI2_EMBED_DIM", 1536))
        local_weights = str(getattr(project_config, "UNI2_LOCAL_WEIGHTS_PATH", "") or "").strip()
        hf_model_name = getattr(project_config, "UNI2_HF_MODEL_NAME", "hf-hub:MahmoodLab/UNI2-h")

        if local_weights:
            base_model = timm.create_model(
                "vit_giant_patch14_224",
                img_size=image_size,
                patch_size=14,
                depth=24,
                num_heads=24,
                init_values=1e-5,
                embed_dim=embed_dim,
                mlp_ratio=2.66667 * 2,
                num_classes=0,
                no_embed_class=True,
                mlp_layer=SwiGLUPacked,
                act_layer=torch.nn.SiLU,
                reg_tokens=8,
                dynamic_img_size=True,
                pretrained=False,
            )
            checkpoint = torch.load(local_weights, map_location="cpu")
            if isinstance(checkpoint, dict):
                for key in ("state_dict", "model", "module"):
                    nested = checkpoint.get(key)
                    if isinstance(nested, dict):
                        checkpoint = nested
                        break
            if not isinstance(checkpoint, dict):
                raise ValueError("UNI2 checkpoint must be a state_dict or contain a `state_dict`/`model` key.")
            cleaned_state_dict = {
                str(key).removeprefix("module."): value
                for key, value in checkpoint.items()
            }
            base_model.load_state_dict(cleaned_state_dict, strict=False)
        else:
            try:
                base_model = timm.create_model(
                    hf_model_name,
                    pretrained=True,
                    num_classes=0,
                    img_size=image_size,
                    dynamic_img_size=True,
                )
            except Exception as exc:
                raise RuntimeError(
                    "Failed to load UNI2 from Hugging Face. Set `UNI2_LOCAL_WEIGHTS_PATH` in liver_predict/config.py "
                    "or ensure the environment can access the official UNI2 weights."
                ) from exc

        for param in base_model.parameters():
            param.requires_grad = False
        return base_model, image_size

    def _build_cache_path(self, img_path, cache_dir=None):
        if not cache_dir:
            return None
        cache_subdir = os.path.join(cache_dir, f"features_{self.cache_tag}")
        os.makedirs(cache_subdir, exist_ok=True)
        return os.path.join(cache_subdir, os.path.basename(img_path).replace(".png", ".pt"))

    def _load_cached_feature(self, cache_path):
        if cache_path is None or not os.path.exists(cache_path):
            return None
        try:
            return torch.load(cache_path, map_location="cpu")
        except Exception as exc:
            print(f"Failed to load cache {cache_path}, regenerating: {exc}")
            try:
                os.remove(cache_path)
            except OSError:
                pass
            return None

    def load_image(self, img_path):
        try:
            with Image.open(img_path) as img:
                return self.transform(img.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(f"Image load failed: {img_path}, error: {exc}") from exc

    @torch.no_grad()
    def extract_with_cache(self, img_path, cache_dir=None):
        return self.extract_paths_with_cache([img_path], cache_dir=cache_dir)[0]

    @torch.no_grad()
    def extract_paths_with_cache(
        self,
        img_paths,
        cache_dir=None,
        batch_size=FEATURE_EXTRACT_BATCH_SIZE,
        preprocess_workers=FEATURE_PREPROCESS_WORKERS,
        progress_desc=None,
    ):
        if not img_paths:
            return []

        cache_paths = [self._build_cache_path(img_path, cache_dir=cache_dir) for img_path in img_paths]
        results = [None] * len(img_paths)
        cache_miss_indices = []

        for idx, cache_path in enumerate(cache_paths):
            cached = self._load_cached_feature(cache_path)
            if cached is not None:
                results[idx] = cached
            else:
                cache_miss_indices.append(idx)

        if not cache_miss_indices:
            return results

        batch_size = max(1, int(batch_size))
        preprocess_workers = max(1, min(int(preprocess_workers), len(cache_miss_indices)))
        batch_starts = range(0, len(cache_miss_indices), batch_size)
        if progress_desc:
            batch_starts = tqdm(batch_starts, desc=progress_desc)

        with ThreadPoolExecutor(max_workers=preprocess_workers) as executor:
            for start in batch_starts:
                batch_indices = cache_miss_indices[start:start + batch_size]
                batch_paths = [img_paths[idx] for idx in batch_indices]
                if preprocess_workers > 1:
                    batch_images = list(executor.map(self.load_image, batch_paths))
                else:
                    batch_images = [self.load_image(path) for path in batch_paths]

                batch_tensor = torch.stack(batch_images, dim=0).to(self.device, non_blocking=True)
                batch_features = self.feature_extractor(batch_tensor).flatten(1).cpu()

                for feature_idx, feature in zip(batch_indices, batch_features):
                    results[feature_idx] = feature
                    cache_path = cache_paths[feature_idx]
                    if cache_path is not None:
                        torch.save(feature, cache_path)

        return results


def build_graph(wsi_dir, feature_extractor, device="cpu", coord_norm="minmax", use_aux_label=True):
    files = [f for f in os.listdir(wsi_dir) if f.endswith(".png")]
    if not files:
        raise ValueError(f"No image files found in {wsi_dir}")

    coord_to_idx = {}
    coords = []
    img_paths = []

    for fname in tqdm(files, desc=f"Indexing {os.path.basename(wsi_dir)}"):
        try:
            x, y = _parse_tile_coordinates(fname)
        except Exception as exc:
            print(f"Failed to parse coordinates from {fname}: {exc}")
            continue
        coord_to_idx[(x, y)] = len(coords)
        coords.append([x, y])
        img_paths.append(os.path.join(wsi_dir, fname))

    if not coords:
        raise ValueError(f"Failed to extract any coordinate information from {wsi_dir}")

    all_features = feature_extractor.extract_paths_with_cache(
        img_paths,
        cache_dir=wsi_dir,
        progress_desc=f"Extracting {os.path.basename(wsi_dir)} ({feature_extractor.split})",
    )

    coords = np.asarray(coords, dtype=np.float32)
    raw_coords = coords.copy()
    if coord_norm == "minmax":
        coords = (coords - coords.min(axis=0)) / (coords.max(axis=0) - coords.min(axis=0) + 1e-8)
    elif coord_norm == "zscore":
        coords = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-8)

    features = torch.stack(all_features).to(device)
    coords_tensor = torch.tensor(coords, dtype=torch.float32).to(device)

    edge_index = []
    for idx, (x, y) in enumerate(coord_to_idx.keys()):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                neighbor = (x + dx, y + dy)
                if neighbor in coord_to_idx:
                    edge_index.append([idx, coord_to_idx[neighbor]])
    if edge_index:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous().to(device)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)

    try:
        label = int(os.path.basename(wsi_dir).split("_")[-1])
    except Exception:
        label = 0

    data_kwargs = dict(
        x=features,
        edge_index=edge_index,
        label=torch.tensor(label, dtype=torch.long),
        pos=coords_tensor,
        raw_pos=torch.tensor(raw_coords, dtype=torch.float32),
        wsi_dir=wsi_dir,
    )
    if use_aux_label:
        aux_label = _build_aux_label(label)
        if aux_label is not None:
            data_kwargs["aux_label"] = aux_label
    return Data(**data_kwargs)


def load_paired_data(
    train_dir,
    train6_dir,
    device=None,
    feature_extractor_type="uni2",
    type="train",
    sample_ratio=1.0,
    batch_size=8,
    handle_missing="skip",
    use_aux_label=True,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_extractor_train = FeatureExtractor(feature_extractor_type, device, split=type).eval().to(device)
    feature_extractor_train6 = FeatureExtractor(feature_extractor_type, device, split=type).eval().to(device)

    train_wsi_dirs = [f for f in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, f))]
    train6_wsi_dirs = [os.path.join(train6_dir, wsi_name) for wsi_name in train_wsi_dirs]

    existing_pairs = []
    single_mode_wsis = []
    for train_wsi, train6_wsi in zip(train_wsi_dirs, train6_wsi_dirs):
        train_wsi_path = os.path.join(train_dir, train_wsi)
        if os.path.exists(train6_wsi):
            train6_files = [f for f in os.listdir(train6_wsi) if f.endswith(".png")]
            if train6_files:
                existing_pairs.append((train_wsi_path, train6_wsi))
            elif handle_missing == "use_single":
                print(f"Warning: no image files in {train6_wsi}")
                single_mode_wsis.append((train_wsi_path, None))
        elif handle_missing == "use_single":
            print(f"Warning: missing paired directory for {train_wsi} in {train6_dir}")
            single_mode_wsis.append((train_wsi_path, None))

    all_data = existing_pairs + single_mode_wsis
    if not all_data:
        raise ValueError("No valid WSI directories were found")

    paired_train_dirs, paired_train6_dirs = zip(*all_data)
    paired_train_dirs = list(paired_train_dirs)
    paired_train6_dirs = list(paired_train6_dirs)

    if sample_ratio < 1.0 and type == "train":
        np.random.seed(42)
        n_samples = max(1, int(len(paired_train_dirs) * sample_ratio))
        sampled_indices = np.random.choice(len(paired_train_dirs), size=n_samples, replace=False).tolist()
        paired_train_dirs = [paired_train_dirs[i] for i in sampled_indices]
        paired_train6_dirs = [paired_train6_dirs[i] for i in sampled_indices]
        print(f"Sampling {sample_ratio * 100:.0f}% of training data: {n_samples} WSI slides")

    dataset_train = []
    for train_wsi_dir in tqdm(paired_train_dirs, desc=f"Preprocessing train graphs ({type})"):
        dataset_train.append(build_graph(
            train_wsi_dir,
            feature_extractor_train,
            device=device,
            use_aux_label=use_aux_label,
        ).cpu())

    dataset_train6 = []
    for train6_wsi_dir in tqdm(paired_train6_dirs, desc=f"Preprocessing train6 graphs ({type})"):
        if train6_wsi_dir is not None:
            dataset_train6.append(build_graph(
                train6_wsi_dir,
                feature_extractor_train6,
                device=device,
                use_aux_label=use_aux_label,
            ).cpu())
        else:
            placeholder_data = dataset_train[len(dataset_train6)].clone()
            placeholder_data.x = torch.zeros_like(placeholder_data.x)
            placeholder_data.edge_index = torch.empty((2, 0), dtype=torch.long)
            dataset_train6.append(placeholder_data)

    del feature_extractor_train, feature_extractor_train6
    torch.cuda.empty_cache()

    if type == "train":
        np.random.seed(42)
        shuffle_indices = np.random.permutation(len(dataset_train))
        dataset_train = [dataset_train[i] for i in shuffle_indices]
        dataset_train6 = [dataset_train6[i] for i in shuffle_indices]

    loader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    loader_train6 = DataLoader(dataset_train6, batch_size=batch_size, shuffle=False, pin_memory=True, num_workers=0)
    return loader_train, loader_train6


def load_data(
    root_dir,
    device=None,
    feature_extractor_type="uni2",
    type="train",
    sample_ratio=1.0,
    batch_size=8,
    use_aux_label=True,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_extractor = FeatureExtractor(feature_extractor_type, device, split=type).eval().to(device)
    all_wsi_dirs = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, f))]

    if sample_ratio < 1.0 and type == "train":
        np.random.seed(42)
        n_samples = max(1, int(len(all_wsi_dirs) * sample_ratio))
        all_wsi_dirs = np.random.choice(all_wsi_dirs, size=n_samples, replace=False).tolist()
        print(f"Sampling {sample_ratio * 100:.0f}% of training data: {n_samples} WSI slides")

    dataset = []
    for wsi_dir in tqdm(all_wsi_dirs, desc=f"Preprocessing graphs ({type})"):
        dataset.append(build_graph(
            wsi_dir,
            feature_extractor,
            device=device,
            use_aux_label=use_aux_label,
        ).cpu())

    del feature_extractor
    torch.cuda.empty_cache()
    return DataLoader(dataset, batch_size=batch_size, shuffle=(type == "train"), pin_memory=True, num_workers=0)


