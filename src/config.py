from omegaconf import OmegaConf
from pathlib import Path

def load_config(overrides: list[str] | None = None):
    base = OmegaConf.load("conf/base.yaml")
    if overrides:
        ov = OmegaConf.from_dotlist(overrides)
        base = OmegaConf.merge(base, ov)
    return base

def load_model_cfg(name: str):
    path = Path("conf/modelspace") / f"{name}.yaml"
    return OmegaConf.load(path)
