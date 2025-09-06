# Predictive Analytics with Machine Learning

Repository dimostrativo, professionale e riproducibile, per un workflow end-to-end:
EDA → preprocessing → training → valutazione → report. Include tracking esperimenti, HPO e CLI.

## Avvio rapido

```bash
python -m venv .venv && source .venv/bin/activate
pip install poetry
poetry install
poetry run ds train --model gbdt
```
