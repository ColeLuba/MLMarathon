# MLMarathon

Predicting marathon finish time from pre-race training metrics: OLS vs Ridge vs Lasso vs Elastic Net.

## Setup

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Download `MarathonData.csv` from
https://www.kaggle.com/datasets/girardi69/marathon-time-predictions into `data/`.

## Run

- In VS Code: open `models.py`, pick the `.venv` interpreter, and click **Run Cell** above each `# %%`.
- Or from a terminal: `.venv/bin/python models.py` (figures go to `figures/`).
