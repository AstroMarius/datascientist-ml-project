import pandas as pd

def preprocess(df: pd.DataFrame, encode_gender: bool = True, drop_na: bool = True) -> pd.DataFrame:
    if drop_na:
        df = df.dropna()
    if encode_gender and "gender" in df.columns:
        df["gender"] = df["gender"].map({"M": 0, "F": 1}).fillna(-1).astype(int)
    return df
