"""Do neural networks beat simple rules for daily store/item sales 90 days ahead?

Same task and four architectures as the former ForecastNet notebook (last 30 days in, one value 90 days later out),
re-run in PyTorch with a split by time. The notebook split overlapping windows at random, so near-copies of
validation rows were in training, and it scored the LSTM with the CNN's predictions.

Data: train.csv (date, store, item, sales) from https://www.kaggle.com/c/demand-forecasting-kernels-only
    python deep_models.py path/to/train.csv
"""
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from xgboost import XGBRegressor

WINDOW, LAG = 30, 90
TRAIN_ROWS, EPOCHS, SEEDS = 200_000, 12, (0, 1, 2)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Recurrent(nn.Module):
    """LSTM over the days, optionally after a convolution (the CNN-LSTM)."""

    def __init__(self, conv: bool):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, 64, 3, padding=1), nn.ReLU(), nn.MaxPool1d(2)) if conv else None
        self.lstm, self.out = nn.LSTM(64 if conv else 1, 50, batch_first=True), nn.Linear(50, 1)

    def forward(self, x):
        x = self.conv(x[:, None]).transpose(1, 2) if self.conv else x[..., None]
        return self.out(self.lstm(x)[0][:, -1])


MODELS = {
    "MLP": lambda: nn.Sequential(nn.Linear(WINDOW, 100), nn.ReLU(), nn.Linear(100, 1)),
    "CNN": lambda: nn.Sequential(nn.Unflatten(1, (1, WINDOW)), nn.Conv1d(1, 64, 2), nn.ReLU(), nn.MaxPool1d(2),
                                 nn.Flatten(), nn.Linear(64 * 14, 50), nn.ReLU(), nn.Linear(50, 1)),
    "LSTM": lambda: Recurrent(conv=False),
    "CNN-LSTM": lambda: Recurrent(conv=True),
}


def windows(sales: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sales: series x days. For each target day: the 30 days ending 90 days earlier, and the target's sales."""
    X = np.stack([sales[:, t - LAG - WINDOW + 1:t - LAG + 1] for t in targets], axis=1)
    return X.reshape(-1, WINDOW), sales[:, targets].ravel()


def rmse(pred, y) -> float:
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def fit_predict(make, X, y, Xv, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    mu, sd = X.mean(), X.std()
    tx, ty, tv = (torch.tensor((a - mu) / sd, dtype=torch.float32, device=DEV) for a in (X, y, Xv))
    net = make().to(DEV)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(tx), device=DEV).split(2048):
            opt.zero_grad()
            nn.functional.mse_loss(net(tx[idx]).squeeze(1), ty[idx]).backward()
            opt.step()
    with torch.no_grad():
        return torch.cat([net(b).squeeze(1) for b in tv.split(8192)]).cpu().numpy() * sd + mu


def main(path: str) -> None:
    wide = pd.read_csv(path, parse_dates=["date"]).pivot(index=["store", "item"], columns="date", values="sales")
    days, sales = wide.columns, wide.to_numpy(float)
    assert not np.isnan(sales).any() and (np.diff(days) == np.timedelta64(1, "D")).all()

    test = np.flatnonzero(days >= "2017-10-01")
    first_forecast_made = test[0] - LAG
    train = np.arange(LAG + WINDOW - 1, first_forecast_made)  # every training answer was known before then
    X, y = windows(sales, train)
    Xv, yv = windows(sales, test)
    keep = np.random.default_rng(0).choice(len(X), TRAIN_ROWS, replace=False)
    X, y = X[keep], y[keep]
    print(f"train on sales up to {days[train[-1]].date()}, test {days[test[0]].date()} to {days[test[-1]].date()}: "
          f"{len(yv):,} forecasts, {DEV}\n")

    rows = [("Same weekday, 13 weeks earlier", [rmse(sales[:, test - 91].ravel(), yv)]),
            ("Same weekday, 52 weeks earlier", [rmse(sales[:, test - 364].ravel(), yv)]),
            ("Mean of the last 28 days", [rmse(Xv[:, -28:].mean(1), yv)]),
            ("XGBoost", [rmse(XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                                           random_state=s, device=DEV).fit(X, y).predict(Xv), yv) for s in SEEDS])]
    rows += [(name, [rmse(fit_predict(make, X, y, Xv, s), yv) for s in SEEDS]) for name, make in MODELS.items()]
    print("| Model | Test RMSE | Spread over 3 seeds |\n|---|---|---|")
    for name, r in sorted(rows, key=lambda r: np.mean(r[1])):
        print(f"| {name} | {np.mean(r):.2f} | {f'{min(r):.2f} to {max(r):.2f}' if len(r) > 1 else '-'} |")


if __name__ == "__main__":
    main(sys.argv[1])
