-- MySQL schema for experiment results (written by db/db_writer.py)
-- Database: capstone
-- All result tables reference experiments(id) and are deleted with it (ON DELETE CASCADE).

USE capstone;

CREATE TABLE IF NOT EXISTS experiments (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  symbol VARCHAR(16) NOT NULL,
  data_start DATE NOT NULL,
  data_end DATE NOT NULL,
  annualization_factor INT NOT NULL,
  config_json JSON NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS strategy_results (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  experiment_id BIGINT NOT NULL,
  strategy VARCHAR(64) NOT NULL,
  cagr DOUBLE,
  volatility DOUBLE,
  sharpe DOUBLE,
  mdd DOUBLE,
  max_tuw INT,
  calmar DOUBLE,
  worst_20d DOUBLE,
  final_equity DOUBLE,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_strategy_experiment
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS walkforward_reports (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  experiment_id BIGINT NOT NULL,
  period_label VARCHAR(32) NOT NULL,
  train_start DATE NOT NULL,
  train_end DATE NOT NULL,
  test_start DATE NOT NULL,
  test_end DATE NOT NULL,
  strategy VARCHAR(64) NOT NULL,
  cagr_train DOUBLE,
  cagr_test DOUBLE,
  sharpe_train DOUBLE,
  sharpe_test DOUBLE,
  mdd_train DOUBLE,
  mdd_test DOUBLE,
  max_tuw_train INT,
  max_tuw_test INT,
  calmar_train DOUBLE,
  calmar_test DOUBLE,
  final_equity_train DOUBLE,
  final_equity_test DOUBLE,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_walkforward_experiment
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS sweep_results (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  experiment_id BIGINT NOT NULL,
  param_name VARCHAR(128) NOT NULL,
  param_value VARCHAR(64) NOT NULL,
  strategy VARCHAR(64) NOT NULL,
  cagr DOUBLE,
  volatility DOUBLE,
  sharpe DOUBLE,
  mdd DOUBLE,
  max_tuw INT,
  calmar DOUBLE,
  worst_20d DOUBLE,
  final_equity DOUBLE,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_sweep_experiment
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS significance_tests (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  experiment_id BIGINT NOT NULL,
  strategy VARCHAR(64) NOT NULL,
  compare_to VARCHAR(64) NOT NULL,
  mean_diff DOUBLE,
  p_value DOUBLE,
  method VARCHAR(32) NOT NULL,
  n_iter INT,
  block_size INT,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_significance_experiment
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS tuning_trials (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  experiment_id BIGINT NOT NULL,
  trial_number INT NOT NULL,
  score DOUBLE,
  cagr_test DOUBLE,
  sharpe_test DOUBLE,
  mdd_test DOUBLE,
  params_json JSON NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_tuning_trials_experiment
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS tuning_best (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  experiment_id BIGINT NOT NULL,
  score DOUBLE,
  cagr_test DOUBLE,
  sharpe_test DOUBLE,
  mdd_test DOUBLE,
  params_json JSON NOT NULL,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT fk_tuning_best_experiment
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
    ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE INDEX idx_strategy_results_experiment ON strategy_results (experiment_id);
CREATE INDEX idx_walkforward_experiment ON walkforward_reports (experiment_id);
CREATE INDEX idx_sweep_experiment ON sweep_results (experiment_id);
CREATE INDEX idx_significance_experiment ON significance_tests (experiment_id);
CREATE INDEX idx_tuning_trials_experiment ON tuning_trials (experiment_id);
