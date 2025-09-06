import json
from pathlib import Path
import joblib
from sklearn.metrics import classification_report, confusion_matrix
from src.config import load_config
from src.data_io import load_raw
from src.features import preprocess

def evaluate(artifact: str | None = None):
    cfg = load_config()
    if artifact is None:
        art_dir = Path(cfg.paths.artifacts_dir)
        latest = sorted(art_dir.glob("*.joblib"))[-1]
        artifact = str(latest)

    model = joblib.load(artifact)
    df = load_raw(cfg.paths.raw)
    df = preprocess(df, cfg.features.encode_gender, cfg.features.drop_na)

    X = df.drop(cfg.data.target, axis=1)
    y = df[cfg.data.target]

    y_pred = model.predict(X)
    report = classification_report(y, y_pred, output_dict=True)
    cm = confusion_matrix(y, y_pred).tolist()

    Path("reports").mkdir(exist_ok=True)
    out = {"classification_report": report, "confusion_matrix": cm}
    with open("reports/metrics.json", "w") as f:
        json.dump(out, f, indent=2)

    return out
