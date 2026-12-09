from config.app_config import build_engines, load_settings


def test_state_exit_thresholds_load_from_settings():
    cfg = load_settings()

    _, _, _, state_classifier, _ = build_engines(cfg)

    assert state_classifier.config.defense_exit_tuw == cfg["state_threshold"]["defense_exit_tuw"]
    assert state_classifier.config.max_defense_days == cfg["state_threshold"]["max_defense_days"]


def test_pdf_sensitivity_parameters_are_exposed_in_sweep_config():
    cfg = load_settings()
    sweep_paths = {item["path"] for item in cfg["data"]["sweep"]["parameters"]}

    assert "state_threshold.defense_tuw" in sweep_paths
    assert "risk_budget.defense" in sweep_paths
    assert "risk_budget.recovery" in sweep_paths
    assert "alpha.breakout_k" in sweep_paths
    assert "alpha.momentum_ma_window" in sweep_paths


def test_pdf_diagnostic_and_baseline_parameters_load_from_settings():
    cfg = load_settings()

    assert cfg["alpha"]["require_bullish_breakout_close"] is False
    assert cfg["baseline"]["cppi_floor"] == 0.8
    assert cfg["baseline"]["cppi_multiplier"] == 3.0
    assert cfg["baseline"]["trailing_stop_loss"] == 0.10
    assert cfg["baseline"]["trailing_reentry_ma_window"] == 20
    assert cfg["diagnostics"]["enabled"] is True
