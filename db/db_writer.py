"""
db_writer.py — MySQL write helpers for experiment results.

Use DB_ENABLED=1 to enable DB writes in main_experiment.py.
"""

import json

import pymysql


def get_connection(db_config: dict) -> pymysql.connections.Connection:
    """Create a PyMySQL connection."""
    return pymysql.connect(**db_config)


def insert_experiment(
    conn: pymysql.connections.Connection,
    symbol: str,
    data_start: str,
    data_end: str,
    annualization_factor: int,
    config: dict,
) -> int:
    """Insert an experiment row and return its id."""
    config_json = json.dumps(config, ensure_ascii=True)
    sql = (
        "INSERT INTO experiments (symbol, data_start, data_end, annualization_factor, config_json) "
        "VALUES (%s, %s, %s, %s, %s)"
    )
    with conn.cursor() as cursor:
        cursor.execute(sql, (symbol, data_start, data_end, annualization_factor, config_json))
        return int(cursor.lastrowid)


def insert_strategy_results(
    conn: pymysql.connections.Connection,
    experiment_id: int,
    table,
) -> None:
    """Insert strategy results from a DataFrame."""
    sql = (
        "INSERT INTO strategy_results "
        "(experiment_id, strategy, cagr, volatility, sharpe, mdd, max_tuw, calmar, worst_20d, final_equity) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
    )
    with conn.cursor() as cursor:
        for _, row in table.iterrows():
            cursor.execute(
                sql,
                (
                    experiment_id,
                    row["Strategy"],
                    row["CAGR"],
                    row["Volatility"],
                    row["Sharpe"],
                    row["MDD"],
                    row["Max_TUW"],
                    row["Calmar"],
                    row["Worst_20d"],
                    row["Final_Equity"],
                ),
            )


def insert_walkforward_reports(
    conn: pymysql.connections.Connection,
    experiment_id: int,
    report_df,
) -> None:
    """Insert walkforward report rows from DataFrame."""
    sql = (
        "INSERT INTO walkforward_reports "
        "(experiment_id, period_label, train_start, train_end, test_start, test_end, strategy, "
        "cagr_train, cagr_test, sharpe_train, sharpe_test, mdd_train, mdd_test, max_tuw_train, "
        "max_tuw_test, calmar_train, calmar_test, final_equity_train, final_equity_test) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
    )
    with conn.cursor() as cursor:
        for _, row in report_df.iterrows():
            cursor.execute(
                sql,
                (
                    experiment_id,
                    row["Period"],
                    row["Train_Start"],
                    row["Train_End"],
                    row["Test_Start"],
                    row["Test_End"],
                    row["Strategy"],
                    row["CAGR_train"],
                    row["CAGR_test"],
                    row["Sharpe_train"],
                    row["Sharpe_test"],
                    row["MDD_train"],
                    row["MDD_test"],
                    row["Max_TUW_train"],
                    row["Max_TUW_test"],
                    row["Calmar_train"],
                    row["Calmar_test"],
                    row["Final_Equity_train"],
                    row["Final_Equity_test"],
                ),
            )


def insert_sweep_results(
    conn: pymysql.connections.Connection,
    experiment_id: int,
    sweep_df,
) -> None:
    """Insert parameter sweep results from DataFrame."""
    sql = (
        "INSERT INTO sweep_results "
        "(experiment_id, param_name, param_value, strategy, cagr, volatility, sharpe, mdd, max_tuw, calmar, worst_20d, final_equity) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
    )
    with conn.cursor() as cursor:
        for _, row in sweep_df.iterrows():
            cursor.execute(
                sql,
                (
                    experiment_id,
                    row["Param_Name"],
                    str(row["Param_Value"]),
                    row["Strategy"],
                    row["CAGR"],
                    row["Volatility"],
                    row["Sharpe"],
                    row["MDD"],
                    row["Max_TUW"],
                    row["Calmar"],
                    row["Worst_20d"],
                    row["Final_Equity"],
                ),
            )


def insert_significance_tests(
    conn: pymysql.connections.Connection,
    experiment_id: int,
    sig_df,
) -> None:
    """Insert significance test results from DataFrame."""
    sql = (
        "INSERT INTO significance_tests "
        "(experiment_id, strategy, compare_to, mean_diff, p_value, method, n_iter, block_size) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
    )
    with conn.cursor() as cursor:
        for _, row in sig_df.iterrows():
            cursor.execute(
                sql,
                (
                    experiment_id,
                    row["Strategy"],
                    row["Compare_To"],
                    row["Mean_Diff"],
                    row["P_Value"],
                    row["Method"],
                    row["N_Iter"],
                    row.get("Block_Size"),
                ),
            )


def insert_tuning_trials(
    conn: pymysql.connections.Connection,
    experiment_id: int,
    trials_df,
) -> None:
    """Insert tuning trials from DataFrame."""
    sql = (
        "INSERT INTO tuning_trials "
        "(experiment_id, trial_number, score, cagr_test, sharpe_test, mdd_test, params_json) "
        "VALUES (%s, %s, %s, %s, %s, %s, %s)"
    )
    with conn.cursor() as cursor:
        for _, row in trials_df.iterrows():
            cursor.execute(
                sql,
                (
                    experiment_id,
                    int(row["Trial"]),
                    row["Score"],
                    row["CAGR_Test"],
                    row["Sharpe_Test"],
                    row["MDD_Test"],
                    row["Params_JSON"],
                ),
            )


def insert_tuning_best(
    conn: pymysql.connections.Connection,
    experiment_id: int,
    best_row: dict,
) -> None:
    """Insert best tuning result."""
    sql = (
        "INSERT INTO tuning_best "
        "(experiment_id, score, cagr_test, sharpe_test, mdd_test, params_json) "
        "VALUES (%s, %s, %s, %s, %s, %s)"
    )
    with conn.cursor() as cursor:
        cursor.execute(
            sql,
            (
                experiment_id,
                best_row["Score"],
                best_row["CAGR_Test"],
                best_row["Sharpe_Test"],
                best_row["MDD_Test"],
                best_row["Params_JSON"],
            ),
        )
