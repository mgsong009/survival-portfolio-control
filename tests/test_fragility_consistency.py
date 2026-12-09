import pandas as pd

from core.survival_engine import SurvivalConfig, SurvivalEngine


def test_fragility_online_equals_rolling():
    returns = pd.Series(
        [0.01, -0.02, 0.03, -0.01, -0.04, 0.02],
        index=pd.date_range("2020-01-01", periods=6),
    )
    engine = SurvivalEngine(
        SurvivalConfig(
            fragility_window=3,
            fragility_warmup_fill=0.5,
        )
    )

    rolling = engine.compute_fragility(returns)

    online_values = []
    for i in range(len(returns)):
        window = returns.iloc[: i + 1]
        if len(window) >= engine.config.fragility_window:
            online_values.append(float((window.iloc[-engine.config.fragility_window :] < 0).mean()))
        else:
            online_values.append(engine.config.fragility_warmup_fill)
    online = pd.Series(online_values, index=returns.index, name="fragility")

    pd.testing.assert_series_equal(rolling, online)
