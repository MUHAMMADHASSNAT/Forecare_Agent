"""XGBoost: one model for all 72 hours, with "hours ahead" as a feature."""
import numpy as np
import xgboost as xgb

from src.forecasting.baselines import moving_average
from src.forecasting.dataset import HORIZON


def features(s, origins):
    """One row per (origin, hour ahead). Only uses arrivals before the origin."""
    o = np.asarray(origins)
    h = np.arange(HORIZON)
    t = o[:, None] + h
    scale = s.scale(o)
    nearest = h // 24 + 1                       # whole days back to the latest known same hour
    cols = [s.filled[t - 24 * (nearest + j)] for j in range(7)]
    cols += [s.filled[t - 168 * w] for w in (1, 2, 3)]
    cols += [moving_average(s, o)]
    csum = np.concatenate([[0.0], np.cumsum(s.filled)])
    cols += [np.repeat(((csum[o] - csum[o - n]) / n)[:, None], HORIZON, 1) for n in (6, 24, 72, 672)]
    x = np.stack(cols, axis=-1) / scale[:, None, None]
    extra = np.stack([np.broadcast_to(h, t.shape), np.repeat(scale[:, None], HORIZON, 1)], axis=-1)
    x = np.concatenate([x, extra, s.calendar.values[t]], axis=-1).astype("float32")
    return x.reshape(-1, x.shape[-1])


class GBM:
    """Mean forecast (Poisson loss) plus 10th and 90th percentiles (quantile loss).

    The mean model starts from the 28-day moving average and learns corrections to it.
    """
    GRID = [{"max_depth": d, "min_child_weight": w} for d in (3, 5) for w in (20, 200)]

    @staticmethod
    def _matrix(s, origins, kind, labels=True):
        o = np.asarray(origins)
        scale = np.repeat(s.scale(o), HORIZON)
        x = features(s, o)
        y = s.targets(o).ravel() if labels else np.zeros(len(x))
        keep = ~np.isnan(y)
        if kind == "mean":
            base = np.log(np.maximum(moving_average(s, o).ravel(), 0.05))
            return xgb.DMatrix(x[keep], y[keep], base_margin=base[keep])
        return xgb.DMatrix(x[keep], (y / scale)[keep])

    def fit(self, s, seed=0):
        tr, va = s.origins("train", 7), s.origins("val", 13)
        common = {"tree_method": "hist", "eta": 0.05, "subsample": 0.7, "colsample_bytree": 0.7,
                  "seed": seed, "max_bin": 128}
        dtr, dva = self._matrix(s, tr, "mean"), self._matrix(s, va, "mean")
        self.table, best = [], None
        for g in self.GRID:
            m = xgb.train({**common, **g, "objective": "count:poisson", "eval_metric": "poisson-nloglik"},
                          dtr, 600, evals=[(dva, "val")], early_stopping_rounds=30, verbose_eval=False)
            self.table.append({**g, "trees": m.best_iteration + 1, "val_loss": m.best_score})
            if best is None or m.best_score < best[0]:
                best = (m.best_score, g, m[:m.best_iteration + 1])
        _, g, self.mean = best
        dtr, dva = self._matrix(s, tr, "quantile"), self._matrix(s, va, "quantile")
        self.q = []
        for a in (0.1, 0.9):
            m = xgb.train({**common, **g, "objective": "reg:quantileerror", "quantile_alpha": a},
                          dtr, 600, evals=[(dva, "val")], early_stopping_rounds=30, verbose_eval=False)
            self.q.append(m[:m.best_iteration + 1])
        return self

    def predict(self, s, origins):
        shape = (len(origins), HORIZON)
        mean = self.mean.predict(self._matrix(s, origins, "mean", False)).reshape(shape)
        d, scale = self._matrix(s, origins, "quantile", False), s.scale(origins)[:, None]
        a, b = (np.maximum(m.predict(d).reshape(shape) * scale, 0) for m in self.q)
        return mean, np.minimum(a, b), np.maximum(a, b)

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        for m, n in zip([self.mean, *self.q], ("mean", "q10", "q90")):
            m.save_model(folder / f"xgboost_{n}.json")

    @classmethod
    def load(cls, folder):
        self = cls()
        self.mean, *self.q = [xgb.Booster(model_file=str(folder / f"xgboost_{n}.json"))
                              for n in ("mean", "q10", "q90")]
        return self
