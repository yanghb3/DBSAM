import json

from liver_predict.utils.run_utils import (
    PROJECT_DIR,
    get_run_paths,
    resolve_project_path,
    resolve_run_dir,
)



def resolve_temperature_path(config=None, temperature_path=None):
    if temperature_path:
        return resolve_project_path(temperature_path)

    if config is not None:
        configured = getattr(config, "TEMPERATURE_PATH", None)
        if configured:
            return resolve_project_path(configured)

        resume_path = getattr(config, "RESUME", None)
        run_dir = resolve_run_dir(config=config, checkpoint_path=resume_path)
        if run_dir is not None:
            return get_run_paths(run_dir)["temperature_json"]

        resolved_resume = resolve_project_path(resume_path)
        if resolved_resume is not None:
            return resolved_resume.with_suffix(".temperature.json")

    return PROJECT_DIR / "checkpoints" / "temperature.json"


def load_temperature(config=None, temperature_path=None, default=1.0):
    path = resolve_temperature_path(config=config, temperature_path=temperature_path)
    if path is None or not path.exists():
        return float(default), path

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    value = payload.get("temperature", default)
    return float(value), path


def apply_temperature(logits, temperature):
    if temperature is None:
        return logits
    temperature = float(temperature)
    if abs(temperature - 1.0) < 1e-8:
        return logits
    return logits / temperature

