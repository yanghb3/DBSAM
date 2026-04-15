"""Core package for training, evaluation, analysis, baselines, and preprocessing."""

__all__ = [
    "Config",
    "load_data",
    "load_paired_data",
    "WSIModel",
    "WSIDualMagnificationModel",
]


def __getattr__(name):
    if name == "Config":
        from .config import Config
        return Config
    if name in {"load_data", "load_paired_data"}:
        from .data import load_data, load_paired_data
        return {"load_data": load_data, "load_paired_data": load_paired_data}[name]
    if name in {"WSIModel", "WSIDualMagnificationModel"}:
        from .model import WSIModel, WSIDualMagnificationModel
        return {
            "WSIModel": WSIModel,
            "WSIDualMagnificationModel": WSIDualMagnificationModel,
        }[name]
    raise AttributeError(f"module 'liver_predict' has no attribute {name!r}")
