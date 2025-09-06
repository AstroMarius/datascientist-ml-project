from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score
from importlib import import_module

from src.config import load_config, load_model_cfg
from src.data_io import load_raw
from src.features import preprocess

def resolve_estimator(fullname: str):
    module_name, cls_name = fullname.rsplit(".", 1)
    return getattr(import_module(module_name), cls_name)

def train(model_name: str = "logistic", overrides: list[str] | None = None):
    cfg = load_config(overrides)
    mcfg = load_model_cfg(model_name)

    df = load_raw(cfg.paths.raw)
    df = preprocess(df, cfg.features.encode_gender, cfg.features.drop_na)
    X = df.drop(cfg.data.target, axis=1)
    y = df[cfg.data.target]

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.data.test_size, random_state=cfg.data.random_state)

    Estimator = resolve_estimator(mcfg.model.estimator)
    model = Estimator(**mcfg.model.params)

    scores = cross_val_score(model, Xtr, ytr, cv=cfg.train.cv_folds, scoring="accuracy")
    model.fit(Xtr, ytr)
    acc = accuracy_score(yte, model.predict(Xte))

    Path(cfg.paths.artifacts_dir).mkdir(parents=True, exist_ok=True)
    out = Path(cfg.paths.artifacts_dir) / f"{mcfg.model.name}.joblib"
    joblib.dump(model, out)

    return {"cv_mean_acc": scores.mean(), "test_acc": acc, "artifact": str(out)}
