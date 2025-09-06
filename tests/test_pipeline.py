from src.config import load_config
from src.data_io import load_raw
from src.features import preprocess

def test_data_pipeline():
    cfg = load_config()
    df = load_raw(cfg.paths.raw)
    assert not df.empty
    df2 = preprocess(df)
    assert len(df2) <= len(df)
