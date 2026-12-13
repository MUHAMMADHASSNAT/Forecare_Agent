import numpy as np
import pandas as pd
import pytest

from src.forecasting import baselines, metrics
from src.forecasting.dataset import HORIZON, calendar_features, fill_causal, make_series
from src.forecasting.gbm import features


def series(y=None, days=120):
    idx = pd.date_range("2021-01-01", periods=days * 24, freq="h")
    if y is None:
        y = np.random.default_rng(0).poisson(3 + 2 * np.sin(idx.hour / 24 * 2 * np.pi)).astype(float)
    return make_series("toy", y, idx, "IR", idx[24 * 60], idx[24 * 90])


def test_fill_uses_only_the_past():
    y = np.random.default_rng(1).poisson(4, 24 * 40).astype(float)
    y[900] = np.nan
    changed = y.copy()
    changed[901:] += 50
    assert fill_causal(y)[900] == fill_causal(changed)[900]


def test_splits_do_not_overlap():
    s = series()
    assert s.origins("train").max() + HORIZON <= s.val_start
    assert s.origins("val").min() >= s.val_start
    assert s.origins("val").max() + HORIZON <= s.test_start
    assert s.origins("test").max() + HORIZON <= len(s.y)


@pytest.mark.parametrize("model", ["naive", "average", "xgboost", "neural"])
def test_no_model_input_sees_the_future(model):
    o = 24 * 70 + 5
    a = series()
    y = a.y.copy()
    y[o:] = 99
    b = series(y)

    def inputs(s):
        if model == "naive":
            return baselines.seasonal_naive(s, [o])
        if model == "average":
            return baselines.moving_average(s, [o])
        if model == "xgboost":
            return features(s, [o])
        from src.forecasting.neural import batch
        return np.concatenate([t.numpy().ravel() for t in batch(s, [o])])
    assert np.array_equal(inputs(a), inputs(b))


def test_moving_average_is_aligned_to_the_hour():
    y = np.tile(np.arange(24.0), 120)
    s = series(y)
    for o in (24 * 70, 24 * 70 + 5):
        assert np.allclose(baselines.moving_average(s, [o])[0], y[o:o + HORIZON])
        assert np.allclose(baselines.seasonal_naive(s, [o])[0], y[o:o + HORIZON])


def test_neural_profile_is_aligned_and_untrained_net_equals_average():
    import torch
    from src.forecasting.neural import NETS, batch
    s = series(np.tile(np.arange(24.0) + 1, 120))
    o = [24 * 70 + 5]
    enc, dec, prof, scale = batch(s, o)
    assert torch.allclose(enc[..., 0], enc[..., 2])
    for net in NETS.values():
        mean, lo, hi = net(16).eval()(enc, dec, prof)
        assert np.allclose((mean * scale).detach().numpy(), baselines.moving_average(s, o), rtol=1e-4)
        assert (lo <= mean).all() and (mean <= hi).all()


def test_score_by_hand():
    y = np.ones((2, HORIZON))
    y[0, 0] = np.nan
    r = metrics.score(y, np.full_like(y, 2), np.zeros_like(y), np.full_like(y, 3)).set_index("horizon")
    assert r.loc["1-24h", "hourly_MAE"] == 1 and r.loc["all 72h", "hourly_coverage"] == 100
    assert r.loc["1-24h", "daily_MAE"] == 24 and r.loc["1-24h", "daily_MAPE"] == 100


def test_calendar_ramadan_and_eid():
    f = calendar_features(pd.date_range("2021-04-01", "2021-05-31", freq="D"), "IR")
    assert f.loc["2021-04-20", "ramadan"] == 1 and f.loc["2021-04-05", "ramadan"] == 0
    assert f.loc["2021-05-14", "eid"] == 1
