import optuna
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import GradientBoostingClassifier
from src.config import load_config
from src.data_io import load_raw
from src.features import preprocess

def objective(trial):
    cfg = load_config()
    df = load_raw(cfg.paths.raw)
    df = preprocess(df, cfg.features.encode_gender, cfg.features.drop_na)
    X = df.drop(cfg.data.target, axis=1)
    y = df[cfg.data.target]

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
    }
    model = GradientBoostingClassifier(**params)
    scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
    return scores.mean()

def run_hpo(n_trials: int = 25):
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_trial.params
