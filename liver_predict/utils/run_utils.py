import json
import re
from datetime import datetime
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]


def resolve_project_path(path_value):
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_DIR / path
    return path


def _sanitize_token(value):
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip())
    token = re.sub(r"_+", "_", token).strip("._-")
    return token


def _json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    return str(value)


def get_runs_root(config=None):
    configured = getattr(config, "RUNS_ROOT", "runs") if config is not None else "runs"
    return resolve_project_path(configured)


def build_run_id(config=None, run_name=None):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = _sanitize_token(run_name or getattr(config, "RUN_NAME", ""))
    if not suffix and config is not None:
        parts = [
            getattr(config, "MODEL_TYPE", ""),
            getattr(config, "FUSION_TYPE", ""),
            getattr(config, "FEATURE_EXTRACTOR", ""),
        ]
        suffix = _sanitize_token("_".join(part for part in parts if part))
    return f"{timestamp}_{suffix}" if suffix else timestamp


def get_run_paths(run_dir):
    run_dir = Path(run_dir)
    eval_dir = run_dir / "eval"
    explain_dir = run_dir / "explain"
    return {
        "run_dir": run_dir,
        "checkpoints": run_dir / "checkpoints",
        "eval": eval_dir,
        "confidence_diagnostics": eval_dir / "confidence_diagnostics",
        "temperature_scaling": eval_dir / "temperature_scaling",
        "temperature_json": eval_dir / "temperature_scaling" / "temperature.json",
        "high_confidence_errors": eval_dir / "high_confidence_errors",
        "explain_root": explain_dir,
        "explain_outputs": explain_dir / "spatial_stats",
        "explain_distance_by_wsi": explain_dir / "distance_by_wsi",
        "explain_branch_consistency": explain_dir / "branch_consistency",
        "explain_local_global": explain_dir / "local_global",
        "explain_perturbation": explain_dir / "perturbation",
    }


def infer_run_dir_from_path(path_value, config=None):
    path = resolve_project_path(path_value)
    if path is None:
        return None
    runs_root = get_runs_root(config)
    try:
        relative = path.resolve().relative_to(runs_root.resolve())
    except Exception:
        return None
    if not relative.parts:
        return None
    return runs_root / relative.parts[0]


def resolve_run_dir(config=None, checkpoint_path=None, run_dir=None, artifact_path=None):
    if run_dir:
        return resolve_project_path(run_dir)

    for candidate in (artifact_path, checkpoint_path):
        inferred = infer_run_dir_from_path(candidate, config=config)
        if inferred is not None:
            return inferred

    configured_run_dir = getattr(config, "RUN_DIR", None) if config is not None else None
    if configured_run_dir:
        return resolve_project_path(configured_run_dir)

    if config is not None:
        resume_path = getattr(config, "RESUME", None)
        inferred = infer_run_dir_from_path(resume_path, config=config)
        if inferred is not None:
            return inferred

    return None


def assign_run_to_config(config, run_dir):
    run_dir = Path(run_dir)
    paths = get_run_paths(run_dir)
    config.RUN_DIR = str(run_dir)
    config.RUN_ID = run_dir.name
    config.SAVE_DIR = str(paths["checkpoints"])
    config.ATTENTION_CSV_DIR = str(paths["eval"])
    if not getattr(config, "TEMPERATURE_PATH", None):
        config.TEMPERATURE_PATH = str(paths["temperature_json"])
    return paths


def create_run(config=None, run_name=None):
    runs_root = get_runs_root(config)
    runs_root.mkdir(parents=True, exist_ok=True)

    run_id = build_run_id(config=config, run_name=run_name)
    run_dir = runs_root / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = runs_root / f"{run_id}_v{suffix}"
        suffix += 1

    run_dir.mkdir(parents=True, exist_ok=False)
    paths = get_run_paths(run_dir)
    for key in (
        "checkpoints",
        "eval",
        "confidence_diagnostics",
        "temperature_scaling",
        "high_confidence_errors",
        "explain_root",
    ):
        paths[key].mkdir(parents=True, exist_ok=True)

    if config is not None:
        assign_run_to_config(config, run_dir)

    return paths


def write_run_metadata(config, run_dir, extra=None):
    run_dir = Path(run_dir)
    payload = {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": _json_safe(dict(sorted(vars(config).items()))) if config is not None else {},
    }
    if extra:
        payload["extra"] = _json_safe(extra)

    meta_path = run_dir / "run_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    config_path = run_dir / "config_snapshot.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(payload["config"], f, ensure_ascii=False, indent=2)

    return meta_path, config_path


def resolve_eval_dir(config=None, checkpoint_path=None, run_dir=None):
    resolved_run_dir = resolve_run_dir(config=config, checkpoint_path=checkpoint_path, run_dir=run_dir)
    if resolved_run_dir is not None:
        return get_run_paths(resolved_run_dir)["eval"]
    fallback = getattr(config, "ATTENTION_CSV_DIR", "result_visualization") if config is not None else "result_visualization"
    return resolve_project_path(fallback)


def resolve_artifact_dir(name, config=None, checkpoint_path=None, run_dir=None, fallback=None):
    resolved_run_dir = resolve_run_dir(config=config, checkpoint_path=checkpoint_path, run_dir=run_dir)
    if resolved_run_dir is not None:
        paths = get_run_paths(resolved_run_dir)
        if name in paths:
            return paths[name]
        return paths["run_dir"] / name
    return resolve_project_path(fallback or name)

