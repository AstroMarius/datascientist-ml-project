import pandas as pd
from pathlib import Path

def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def save_processed(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
