"""Seasonal naive, moving average and SARIMA."""
import warnings

import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.forecasting.dataset import HORIZON


def seasonal_naive(s, origins):
    """Same hour, same weekday, one week earlier."""
    return s.filled[np.asarray(origins)[:, None] + np.arange(HORIZON) - 168]


def moving_average(s, origins):
    """Same hour of day averaged over the last 28 days. An extra, stronger simple baseline."""
    o = np.asarray(origins)
    profile = s.filled[o[:, None] + np.arange(-24 * 28, 0)].reshape(len(o), 28, 24).mean(axis=1)
    return np.tile(profile, (1, HORIZON // 24))


class Sarima:
    """Hourly SARIMA with a 24-hour season.

    Parameters are estimated once, on the last 12 weeks of training data (the full series
    is too slow on a laptop). Each forecast then uses the 8 weeks before its origin.
    """
    CANDIDATES = [((1, 0, 1), (0, 1, 1, 24)), ((2, 0, 1), (0, 1, 1, 24)),
                  ((1, 0, 1), (1, 1, 1, 24)), ((1, 1, 1), (0, 1, 1, 24))]

    def fit(self, s):
        y = s.y[s.val_start - 24 * 7 * 12:s.val_start]
        self.table = []
        best = None
        for order, seasonal in self.CANDIDATES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = SARIMAX(y, order=order, seasonal_order=seasonal).fit(disp=False, maxiter=60)
            # Compare on validation, not AIC: AIC is not comparable across differencing orders.
            val = s.origins("val", 24 * 7)
            mae = np.nanmean(np.abs(self._forecast(r, s, val) - s.targets(val)))
            self.table.append({"order": str(order), "seasonal": str(seasonal), "val_MAE": mae})
            if best is None or mae < best:
                best, self.result = mae, r
        return self

    @staticmethod
    def _forecast(result, s, origins):
        out = [result.apply(s.y[o - 24 * 56:o]).forecast(HORIZON) for o in origins]
        return np.maximum(np.array(out), 0)

    def predict(self, s, origins):
        return self._forecast(self.result, s, origins)


def residual_interval(y_val, p_val, p):
    """10th-90th percentile band for models without one, from validation errors.

    Errors are divided by sqrt(forecast) because busy hours vary more.
    """
    z = (y_val - p_val) / np.sqrt(np.maximum(p_val, 0.5))
    lo, hi = np.nanpercentile(z, [10, 90])
    width = np.sqrt(np.maximum(p, 0.5))
    return np.maximum(p + lo * width, 0), np.maximum(p + hi * width, 0)
