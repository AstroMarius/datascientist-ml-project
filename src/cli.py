import typer
from src.modeling.train import train
from src.modeling.eval import evaluate
from src.modeling.search import run_hpo

app = typer.Typer(help="Data Science Pipeline CLI")

@app.command()
def run_preprocess():
    print("Preprocess step orchestrated in training.")

@app.command()
def train_cmd(model: str = "logistic"):
    res = train(model_name=model)
    typer.echo(res)

@app.command()
def eval_cmd(artifact: str = typer.Option(None)):
    res = evaluate(artifact)
    typer.echo("metrics saved to reports/metrics.json")

@app.command()
def hpo(trials: int = 25):
    best = run_hpo(trials)
    typer.echo(best)

if __name__ == "__main__":
    app()
