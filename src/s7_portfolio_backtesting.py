import pandas as pd
import numpy as np

from sklearn.metrics import roc_auc_score

from src.constants import (
    PRICE_PATH,
    TEST_PREDICTIONS_PATH,
    TARGET,
    DAILY_RANKING_RESULTS_PATH,
    RANKING_SUMMARY_PATH,
    BACKTEST_PERFORMANCE_SUMMARY_PATH,
    BACKTEST_COST_IMPACT_SUMMARY_PATH,
    BACKTEST_DAILY_RETURNS_PATH,
    BACKTEST_PORTFOLIO_VALUES_PATH,
    BACKTEST_TRADING_DETAILS_PATH
)

# define the predicted probability columns
PREDICTION_COLUMNS = [
    "logistic_regression_price_only",
    "logistic_regression_price_news",
    "lightgbm_price_only",
    "lightgbm_price_news"
]

# define the number of stocks selected
TOP_N = 10

# define the transaction cost per dollar traded
TRANSACTION_COST = 0.001

# define the initial portfolio value
INITIAL_PORTFOLIO_VALUE = 10_000

# define the number of trading days per year for annualization
TRADING_DAYS_PER_YEAR = 252

# define the daily risk-free rate (for simplicity)
RISK_FREE_RATE = 0.0


def load_test_predictions() -> pd.DataFrame:
    """load and verify the held-out test predictions from s6"""

    # load the test predictions
    test_predictions = pd.read_parquet(TEST_PREDICTIONS_PATH)

    # verify that the prediction dataset is not empty
    if test_predictions.empty:
        raise ValueError("test prediction dataset is empty")

    # verify that all required columns exist
    required_columns = [
        "trading_date",
        "Stock_symbol",
        "target_end_date",
        "return_1d",
        TARGET,
        *PREDICTION_COLUMNS
    ]

    assert set(required_columns).issubset(test_predictions.columns)

    # verify that required columns contain no missing values
    assert test_predictions[required_columns].notna().all().all()

    # verify that realized returns are finite
    assert np.isfinite(test_predictions["return_1d"]).all()

    # verify that classification targets are binary
    assert test_predictions[TARGET].isin([0, 1]).all()

    # identify the number of stocks
    n_stocks = test_predictions["Stock_symbol"].nunique()

    # verify that each stock-day pair appears only once
    assert not test_predictions.duplicated(
        subset=["trading_date", "Stock_symbol"]
    ).any()

    # verify that every prediction date includes all stocks
    assert (
        test_predictions.groupby("trading_date")["Stock_symbol"]
        .nunique()
        .eq(n_stocks)
        .all()
    )

    # verify that all predicted probabilities are finite
    assert np.isfinite(
        test_predictions[PREDICTION_COLUMNS]
    ).all().all()

    # verify that predicted probabilities are between 0 and 1
    assert (
        (test_predictions[PREDICTION_COLUMNS] >= 0)
        & (test_predictions[PREDICTION_COLUMNS] <= 1)
    ).all().all()

    # verify that target end dates occur after prediction dates
    assert (
        test_predictions["target_end_date"]
        > test_predictions["trading_date"]
    ).all()

    return test_predictions


def load_open_prices(tickers: list[str]) -> pd.DataFrame:
    """load and verify historical adjusted opening prices"""

    # load the historical price data
    prices = pd.read_parquet(PRICE_PATH)

    # extract adjusted opening prices
    open_prices = prices.xs("Open", axis=1, level="Price")

    # verify that all required stocks exist in the price data
    assert set(tickers).issubset(open_prices.columns)

    # select the stock universe and sort trading dates
    open_prices = open_prices.loc[:, tickers].sort_index()

    # verify that all required stocks are included in the correct order
    assert list(open_prices.columns) == tickers

    # verify that trading dates are unique and chronological
    assert open_prices.index.is_unique
    assert open_prices.index.is_monotonic_increasing

    return open_prices


def build_holding_periods(
    test_predictions: pd.DataFrame,
    open_prices: pd.DataFrame
) -> pd.DataFrame:
    """construct and verify daily holding-period schedules"""

    # extract and sort the unique prediction dates
    prediction_dates = pd.DatetimeIndex(
        test_predictions["trading_date"].unique()
    ).sort_values()

    # extract the complete trading calendar
    trading_dates = open_prices.index

    # identify the position of each prediction date
    # adding 1 or 2 accesses subsequent trading days rather than calendar days
    date_positions = trading_dates.get_indexer(prediction_dates)

    # verify that every prediction date exists in the trading calendar
    assert (date_positions >= 0).all()

    # verify that two subsequent trading dates are available
    assert (date_positions + 2 < len(trading_dates)).all()

    # identify execution and valuation dates
    execution_dates = trading_dates[date_positions + 1]
    valuation_dates = trading_dates[date_positions + 2]

    # construct the daily holding-period schedule
    holding_periods = pd.DataFrame({
        "trading_date": prediction_dates,
        "execution_date": execution_dates,
        "valuation_date": valuation_dates
    })

    # verify that execution dates match the next trading dates from s5
    execution_date_map = holding_periods.set_index(
        "trading_date"
    )["execution_date"]

    assert (
        test_predictions["trading_date"]
        .map(execution_date_map)
        .eq(test_predictions["target_end_date"])
        .all()
    )

    # verify that execution occurs after prediction
    assert (
        holding_periods["execution_date"]
        > holding_periods["trading_date"]
    ).all()

    # verify that valuation occurs after execution
    assert (
        holding_periods["valuation_date"]
        > holding_periods["execution_date"]
    ).all()

    # verify that consecutive holding periods are contiguous
    assert execution_dates[1:].equals(valuation_dates[:-1])

    return holding_periods


def compute_holding_period_returns(
    open_prices: pd.DataFrame,
    holding_periods: pd.DataFrame
) -> pd.DataFrame:
    """compute and verify realized open-to-open stock returns"""

    # extract execution and valuation dates
    execution_dates = pd.DatetimeIndex(
        holding_periods["execution_date"]
    )
    valuation_dates = pd.DatetimeIndex(
        holding_periods["valuation_date"]
    )

    # extract opening prices on execution and valuation dates
    execution_prices = open_prices.loc[execution_dates].copy()
    valuation_prices = open_prices.loc[valuation_dates].copy()

    # verify that all required opening prices are finite and positive
    for price_data in [execution_prices, valuation_prices]:
        assert np.isfinite(price_data).all().all()
        assert (price_data > 0).all().all()

    # align valuation prices with their corresponding execution dates
    valuation_prices.index = execution_prices.index

    # compute realized open-to-open stock returns
    holding_returns = (valuation_prices / execution_prices) - 1

    # identify the index as the execution date
    holding_returns.index.name = "execution_date"

    # verify the dimensions of the holding-period returns
    assert holding_returns.shape == (
        len(holding_periods),
        open_prices.shape[1]
    )

    # verify that all realized returns are finite
    assert np.isfinite(holding_returns).all().all()

    # verify that all stock returns are greater than -100%
    assert (holding_returns > -1).all().all()

    return holding_returns


def evaluate_daily_rankings(
    test_predictions: pd.DataFrame,
    top_n: int = TOP_N
) -> pd.DataFrame:
    """evaluate daily cross-sectional stock-ranking performance"""

    # verify the number of selected stocks
    n_stocks = test_predictions["Stock_symbol"].nunique()
    assert 0 < top_n <= n_stocks

    # store the daily ranking evaluation results
    daily_ranking_results = []

    # iterate through each prediction date
    for date, daily_data in test_predictions.groupby("trading_date"):

        # iterate through the model configurations
        for model_name in PREDICTION_COLUMNS:

            # extract the predicted probabilities and realized outcomes
            y_prob = daily_data[model_name]
            y_true = daily_data[TARGET]
            realized_returns = daily_data["return_1d"]

            # compute daily ROC-AUC
            daily_auc = roc_auc_score(y_true, y_prob)

            # compute Spearman rank correlation
            rank_correlation = y_prob.rank().corr(
                realized_returns.rank()
            )

            # select the top-ranked stocks
            # use stock symbols to break ties deterministically
            top_stocks = daily_data.sort_values(
                [model_name, "Stock_symbol"],
                ascending=[False, True]
            ).head(top_n)

            # compute the proportion of selected stocks
            # outperforming the daily median return
            top_n_hit_rate = top_stocks[TARGET].mean()

            # store the daily ranking evaluation results
            daily_ranking_results.append({
                "trading_date": date,
                "model": model_name,
                "roc_auc": daily_auc,
                "rank_correlation": rank_correlation,
                "top_n_hit_rate": top_n_hit_rate
            })

    # construct the daily ranking results DataFrame
    daily_ranking_results = pd.DataFrame(daily_ranking_results)

    return daily_ranking_results


def summarize_daily_rankings(
    daily_ranking_results: pd.DataFrame,
    prediction_dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """verify and summarize daily stock-ranking performance"""

    # define the daily ranking metrics
    ranking_metrics = [
        "roc_auc",
        "rank_correlation",
        "top_n_hit_rate"
    ]

    # verify that all expected model configurations exist
    assert set(daily_ranking_results["model"]) == set(PREDICTION_COLUMNS)

    # verify that every model has results for all prediction dates
    for model_name, model_results in daily_ranking_results.groupby("model"):
        assert set(model_results["trading_date"]) == set(prediction_dates)

    # verify that each model-date pair appears only once
    assert not daily_ranking_results.duplicated(
        subset=["trading_date", "model"]
    ).any()

    # verify that all ranking metrics are finite
    assert np.isfinite(
        daily_ranking_results[ranking_metrics]
    ).all().all()

    # summarize daily ranking performance
    ranking_summary = (
        daily_ranking_results.groupby("model", sort=False)[ranking_metrics]
        .agg(["mean", "std"])
    )

    # flatten the multi-level column names
    ranking_summary.columns = [
        f"{stat}_{metric}"
        for metric, stat in ranking_summary.columns
    ]

    # convert the model index into a column
    ranking_summary = ranking_summary.reset_index()

    return ranking_summary


def construct_portfolio_weights(
    test_predictions: pd.DataFrame,
    holding_periods: pd.DataFrame,
    tickers: list[str],
    top_n: int = TOP_N
) -> tuple[dict, dict]:
    """select top-ranked stocks and construct daily equal-weighted portfolios"""

    # verify the number of selected stocks
    n_stocks = len(tickers)
    assert 0 < top_n <= n_stocks

    # extract execution dates
    execution_dates = pd.DatetimeIndex(
        holding_periods["execution_date"]
    )

    # store the selected stocks and target portfolio weights
    selected_stocks = {}
    target_weights = {}

    # iterate through the model configurations
    for model_name in PREDICTION_COLUMNS:

        # rank stocks by predicted probability on each prediction date
        ranked_stocks = test_predictions.sort_values(
            ["trading_date", model_name, "Stock_symbol"],
            ascending=[True, False, True]
        )

        # select the top-ranked stocks on each prediction date
        top_stocks = (
            ranked_stocks.groupby("trading_date")
            .head(top_n)
            .copy()
        )

        # assign equal weights to the selected stocks
        top_stocks["weight"] = 1 / top_n

        # attach the corresponding execution dates
        top_stocks = top_stocks.merge(
            holding_periods[["trading_date", "execution_date"]],
            on="trading_date",
            how="left",
            validate="many_to_one"
        )

        # verify the selected stock coverage
        assert len(top_stocks) == len(holding_periods) * top_n
        assert top_stocks["execution_date"].notna().all()

        # construct the target portfolio weight matrix
        weights = (
            top_stocks.pivot(
                index="execution_date",
                columns="Stock_symbol",
                values="weight"
            )
            .reindex(index=execution_dates, columns=tickers)
            .fillna(0)
        )

        # verify the dimensions of the portfolio weights
        assert weights.shape == (len(holding_periods), n_stocks)

        # verify that exactly top_n stocks have positive weights
        assert (weights > 0).sum(axis=1).eq(top_n).all()

        # verify that portfolio weights sum to 1
        assert np.allclose(weights.sum(axis=1), 1.0)

        # store the selected stocks and target weights
        selected_stocks[model_name] = top_stocks
        target_weights[model_name] = weights

    return selected_stocks, target_weights


def compute_gross_portfolio_returns(
    target_weights: dict,
    holding_returns: pd.DataFrame
) -> pd.DataFrame:
    """compute and verify gross portfolio returns before transaction costs"""

    # store the gross portfolio returns
    gross_returns = {}

    # iterate through the model configurations
    for model_name, weights in target_weights.items():

        # verify identical execution dates and stock ordering
        assert weights.index.equals(holding_returns.index)
        assert weights.columns.equals(holding_returns.columns)

        # compute gross portfolio returns
        model_gross_returns = (weights * holding_returns).sum(axis=1)

        # verify that all holding periods are retained
        assert len(model_gross_returns) == len(holding_returns)

        # verify that gross portfolio returns are finite
        assert np.isfinite(model_gross_returns).all()

        # verify that gross portfolio returns are greater than -100%
        assert (model_gross_returns > -1).all()

        # store the gross portfolio returns
        gross_returns[model_name] = model_gross_returns

    # construct a DataFrame for comparing gross portfolio returns
    gross_returns_df = pd.DataFrame(gross_returns)

    return gross_returns_df


def compute_pre_rebalancing_weights(
    target_weights: dict,
    holding_returns: pd.DataFrame,
    gross_returns_df: pd.DataFrame
) -> dict:
    """compute portfolio weights immediately before each rebalance"""

    # store the pre-rebalancing portfolio weights
    pretrade_weights = {}

    # iterate through the model configurations
    for model_name, weights in target_weights.items():

        # compute the growth factor of each stock position
        position_growth = weights * (1 + holding_returns)

        # compute the total gross portfolio growth factor
        portfolio_growth = 1 + gross_returns_df[model_name]

        # verify that position growth sums to total portfolio growth
        assert np.allclose(
            position_growth.sum(axis=1),
            portfolio_growth
        )

        # compute portfolio weights at the end of each holding period
        end_weights = position_growth.div(portfolio_growth, axis=0)

        # verify that end-of-period weights sum to 1
        assert np.allclose(end_weights.sum(axis=1), 1.0)

        # shift end-of-period weights to the next execution date
        # initialize the first execution date with zero stock weights
        previous_weights = end_weights.shift(1, fill_value=0)

        # verify that the initial portfolio contains no stocks
        assert previous_weights.iloc[0].eq(0).all()

        # verify that all subsequent portfolio weights sum to 1
        assert np.allclose(
            previous_weights.iloc[1:].sum(axis=1),
            1.0
        )

        # verify identical dimensions and alignment
        assert previous_weights.shape == weights.shape
        assert previous_weights.index.equals(weights.index)
        assert previous_weights.columns.equals(weights.columns)

        # verify that all weights are finite and nonnegative
        assert np.isfinite(previous_weights).all().all()
        assert (previous_weights >= 0).all().all()

        # store the pre-rebalancing weights
        pretrade_weights[model_name] = previous_weights

    return pretrade_weights


def compute_transaction_costs(
    target_weights: dict,
    pretrade_weights: dict,
    transaction_cost: float = TRANSACTION_COST
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """compute traded proportions and capital-adjusted transaction costs"""

    # store traded proportions and transaction costs
    traded_proportions = {}
    transaction_costs = {}

    # verify that the transaction cost rate is valid
    assert 0 <= transaction_cost < 1

    # iterate through the model configurations
    for model_name, weights in target_weights.items():

        previous_weights = pretrade_weights[model_name]

        # initialize the transaction cost proportion at zero
        cost_fraction = pd.Series(0.0, index=weights.index)

        # iteratively account for the reduction in investable capital
        # use 20 iterations and verify numerical convergence afterward
        for _ in range(20):

            # compute target positions after deducting transaction costs
            adjusted_weights = weights.mul(1 - cost_fraction, axis=0)

            # compute the total proportion traded
            traded = (
                adjusted_weights - previous_weights
            ).abs().sum(axis=1)

            # update the transaction cost proportion
            cost_fraction = traded * transaction_cost

        # compute the final traded proportions
        adjusted_weights = weights.mul(1 - cost_fraction, axis=0)
        traded = (adjusted_weights - previous_weights).abs().sum(axis=1)

        # verify that the transaction cost calculation converged
        assert np.allclose(
            cost_fraction,
            traded * transaction_cost,
            rtol=0,
            atol=1e-12
        )

        # verify that traded proportions are finite and within valid bounds
        assert np.isfinite(traded).all()
        assert traded.between(0, 2 + 1e-10).all()

        # verify that transaction costs are finite and nonnegative
        assert np.isfinite(cost_fraction).all()
        assert cost_fraction.between(0, 1, inclusive="left").all()

        # store the results
        traded_proportions[model_name] = traded
        transaction_costs[model_name] = cost_fraction

    # construct DataFrames for comparison
    traded_proportions_df = pd.DataFrame(traded_proportions)
    transaction_costs_df = pd.DataFrame(transaction_costs)

    return traded_proportions_df, transaction_costs_df


def compute_net_portfolio_returns(
    gross_returns_df: pd.DataFrame,
    transaction_costs_df: pd.DataFrame,
    holding_periods: pd.DataFrame,
    initial_portfolio_value: float = INITIAL_PORTFOLIO_VALUE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """compute net portfolio returns, cumulative values, and dollar transaction costs"""

    # verify the initial portfolio value
    assert initial_portfolio_value > 0

    # extract execution and valuation dates
    execution_dates = pd.DatetimeIndex(
        holding_periods["execution_date"]
    )
    valuation_dates = pd.DatetimeIndex(
        holding_periods["valuation_date"]
    )

    # verify identical execution dates and model ordering
    assert gross_returns_df.index.equals(transaction_costs_df.index)
    assert gross_returns_df.columns.equals(transaction_costs_df.columns)
    assert gross_returns_df.index.equals(execution_dates)

    # compute daily net portfolio returns
    net_returns_df = (
        (1 - transaction_costs_df) * (1 + gross_returns_df) - 1
    )

    # verify that net returns do not exceed gross returns
    assert (net_returns_df <= gross_returns_df + 1e-12).all().all()

    # verify that net returns are finite and greater than -100%
    assert np.isfinite(net_returns_df).all().all()
    assert (net_returns_df > -1).all().all()

    # compute cumulative portfolio values
    ending_values = (
        initial_portfolio_value * (1 + net_returns_df).cumprod()
    )

    # compute portfolio values before each rebalance
    starting_values = ending_values.shift(
        1, fill_value=initial_portfolio_value
    )

    # compute transaction costs in dollars
    transaction_costs_dollars = starting_values * transaction_costs_df

    # align ending portfolio values with their actual valuation dates
    portfolio_values = ending_values.copy()
    portfolio_values.index = valuation_dates

    # include the initial portfolio value
    initial_values = pd.DataFrame(
        initial_portfolio_value,
        index=execution_dates[:1],
        columns=gross_returns_df.columns
    )

    portfolio_values = pd.concat([initial_values, portfolio_values])
    portfolio_values.index.name = "valuation_date"

    # verify the portfolio values
    assert portfolio_values.shape == (
        len(holding_periods) + 1,
        gross_returns_df.shape[1]
    )
    assert portfolio_values.index.is_unique
    assert portfolio_values.index.is_monotonic_increasing
    assert np.isfinite(portfolio_values).all().all()
    assert (portfolio_values > 0).all().all()

    return net_returns_df, portfolio_values, transaction_costs_dollars


def construct_buy_and_hold_benchmark(
    holding_returns: pd.DataFrame,
    holding_periods: pd.DataFrame,
    net_returns_df: pd.DataFrame,
    portfolio_values: pd.DataFrame,
    transaction_cost: float = TRANSACTION_COST,
    initial_portfolio_value: float = INITIAL_PORTFOLIO_VALUE
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """construct an initially equal-weighted buy-and-hold benchmark"""

    # verify the backtesting configurations
    assert 0 <= transaction_cost < 1
    assert initial_portfolio_value > 0

    # identify the number of stocks
    n_stocks = holding_returns.shape[1]
    assert n_stocks > 0

    # extract execution and valuation dates
    execution_dates = pd.DatetimeIndex(
        holding_periods["execution_date"]
    )
    valuation_dates = pd.DatetimeIndex(
        holding_periods["valuation_date"]
    )

    # compute the initial investable capital after transaction costs
    benchmark_invested_capital = (
        initial_portfolio_value / (1 + transaction_cost)
    )

    # compute the initial transaction cost in dollars
    benchmark_initial_cost = (
        initial_portfolio_value - benchmark_invested_capital
    )

    # allocate the remaining capital equally across all stocks
    benchmark_initial_position = benchmark_invested_capital / n_stocks

    # compute the cumulative growth of each stock position
    benchmark_positions = (
        benchmark_initial_position * (1 + holding_returns).cumprod()
    )

    # compute the total portfolio value after each holding period
    benchmark_ending_values = benchmark_positions.sum(axis=1)

    # compute the portfolio value before each holding period
    benchmark_starting_values = benchmark_ending_values.shift(
        1, fill_value=initial_portfolio_value
    )

    # compute daily benchmark net returns
    benchmark_returns = (
        benchmark_ending_values / benchmark_starting_values
    ) - 1

    # align portfolio values with their valuation dates
    benchmark_values = benchmark_ending_values.copy()
    benchmark_values.index = valuation_dates

    # include the initial portfolio value
    benchmark_values = pd.concat([
        pd.Series(
            initial_portfolio_value,
            index=execution_dates[:1]
        ),
        benchmark_values
    ])

    benchmark_values.index.name = "valuation_date"
    benchmark_values.name = "buy_and_hold"

    # verify benchmark return and portfolio value alignment
    assert benchmark_returns.index.equals(net_returns_df.index)
    assert benchmark_values.index.equals(portfolio_values.index)

    # verify that returns and portfolio values are valid
    assert np.isfinite(benchmark_returns).all()
    assert (benchmark_returns > -1).all()
    assert np.isfinite(benchmark_values).all()
    assert (benchmark_values > 0).all()

    # combine the results for all five strategies
    all_net_returns = net_returns_df.copy()
    all_net_returns["buy_and_hold"] = benchmark_returns

    all_portfolio_values = portfolio_values.copy()
    all_portfolio_values["buy_and_hold"] = benchmark_values

    return all_net_returns, all_portfolio_values, benchmark_initial_cost


def compute_performance_metrics(
    all_net_returns: pd.DataFrame,
    all_portfolio_values: pd.DataFrame,
    transaction_costs_dollars: pd.DataFrame,
    benchmark_initial_cost: float,
    initial_portfolio_value: float = INITIAL_PORTFOLIO_VALUE
) -> pd.DataFrame:
    """compute and verify portfolio performance metrics"""

    # store the portfolio performance metrics
    performance_results = []

    # iterate through all five strategies
    for strategy_name in all_net_returns.columns:

        # extract daily net returns and portfolio values
        daily_returns = all_net_returns[strategy_name]
        values = all_portfolio_values[strategy_name]

        # compute the final portfolio value and total return
        final_value = values.iloc[-1]
        total_return = final_value / initial_portfolio_value - 1

        # compute the number of investment years
        n_years = len(daily_returns) / TRADING_DAYS_PER_YEAR

        # compute the annualized return
        annualized_return = (1 + total_return) ** (1 / n_years) - 1

        # compute annualized volatility
        daily_volatility = daily_returns.std()

        annualized_volatility = (
            daily_volatility * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

        # compute the annualized Sharpe ratio
        assert daily_volatility > 0

        sharpe_ratio = (
            (daily_returns.mean() - RISK_FREE_RATE)
            / daily_volatility
            * np.sqrt(TRADING_DAYS_PER_YEAR)
        )

        # compute maximum drawdown
        running_peak = values.cummax()
        drawdowns = values / running_peak - 1
        max_drawdown = drawdowns.min()

        # compute total transaction costs in dollars
        if strategy_name == "buy_and_hold":
            total_cost = benchmark_initial_cost
        else:
            total_cost = transaction_costs_dollars[strategy_name].sum()

        # verify that compounded daily returns match the final portfolio value
        assert np.isclose(
            initial_portfolio_value * (1 + daily_returns).prod(),
            final_value
        )

        # verify that maximum drawdown is within its valid range
        assert -1 <= max_drawdown <= 0

        # store performance metrics
        performance_results.append({
            "strategy": strategy_name,
            "final_value": final_value,
            "total_return": total_return,
            "annualized_return": annualized_return,
            "annualized_volatility": annualized_volatility,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "total_transaction_cost": total_cost
        })

    # construct the performance summary DataFrame
    performance_summary = pd.DataFrame(performance_results)

    # verify that all numerical metrics are finite
    assert np.isfinite(
        performance_summary.drop(columns="strategy")
    ).all().all()

    return performance_summary


def summarize_transaction_cost_impact(
    gross_returns_df: pd.DataFrame,
    net_returns_df: pd.DataFrame,
    traded_proportions_df: pd.DataFrame,
    transaction_costs_dollars: pd.DataFrame
) -> pd.DataFrame:
    """compare gross and net portfolio performance"""

    # compute cumulative gross portfolio returns without transaction costs
    gross_total_returns = (1 + gross_returns_df).prod() - 1

    # compute cumulative net portfolio returns after transaction costs
    net_total_returns = (1 + net_returns_df).prod() - 1

    # compare gross and net portfolio performance
    cost_impact_summary = pd.DataFrame({
        "gross_total_return": gross_total_returns,
        "net_total_return": net_total_returns,
        "return_drag": gross_total_returns - net_total_returns,
        "mean_traded_proportion": traded_proportions_df.mean(),
        "total_transaction_cost": transaction_costs_dollars.sum()
    })

    # verify that all numerical metrics are finite
    assert np.isfinite(cost_impact_summary).all().all()

    # verify that transaction costs do not improve cumulative returns
    assert (cost_impact_summary["return_drag"] >= -1e-12).all()

    # verify that total transaction costs are nonnegative
    assert (cost_impact_summary["total_transaction_cost"] >= 0).all()

    return cost_impact_summary


def build_trading_details(
    gross_returns_df: pd.DataFrame,
    net_returns_df: pd.DataFrame,
    traded_proportions_df: pd.DataFrame,
    transaction_costs_df: pd.DataFrame,
    transaction_costs_dollars: pd.DataFrame
) -> pd.DataFrame:
    """construct daily trading details for all model-based strategies"""

    # store daily trading details
    trading_details = []

    # iterate through the model configurations
    for model_name in PREDICTION_COLUMNS:

        # construct daily trading details for each model configuration
        details = pd.DataFrame({
            "gross_return": gross_returns_df[model_name],
            "net_return": net_returns_df[model_name],
            "traded_proportion": traded_proportions_df[model_name],
            "transaction_cost_fraction": transaction_costs_df[model_name],
            "transaction_cost_dollars": transaction_costs_dollars[model_name]
        })

        # convert the execution date index into a column
        details = details.rename_axis("execution_date").reset_index()

        # identify the model configuration
        details["model"] = model_name

        # store the trading details
        trading_details.append(details)

    # combine the daily trading details
    trading_details = pd.concat(trading_details, ignore_index=True)

    # verify that all model-date observations are retained
    assert len(trading_details) == (
        len(gross_returns_df) * len(PREDICTION_COLUMNS)
    )

    # verify that each model-date pair appears only once
    assert not trading_details.duplicated(
        subset=["execution_date", "model"]
    ).any()

    # verify that all numerical values are finite
    assert np.isfinite(
        trading_details.drop(columns=["execution_date", "model"])
    ).all().all()

    return trading_details


def save_backtesting_results(
    daily_ranking_results: pd.DataFrame,
    ranking_summary: pd.DataFrame,
    performance_summary: pd.DataFrame,
    cost_impact_summary: pd.DataFrame,
    all_net_returns: pd.DataFrame,
    all_portfolio_values: pd.DataFrame,
    trading_details: pd.DataFrame
) -> None:
    """save and verify all portfolio backtesting results"""

    # prepare the DataFrames and corresponding output paths
    output_data = {
        DAILY_RANKING_RESULTS_PATH: daily_ranking_results,
        RANKING_SUMMARY_PATH: ranking_summary,
        BACKTEST_PERFORMANCE_SUMMARY_PATH: performance_summary,
        BACKTEST_COST_IMPACT_SUMMARY_PATH: (
            cost_impact_summary.rename_axis("strategy").reset_index()
        ),
        BACKTEST_DAILY_RETURNS_PATH: (
            all_net_returns.rename_axis("execution_date").reset_index()
        ),
        BACKTEST_PORTFOLIO_VALUES_PATH: (
            all_portfolio_values.reset_index()
        ),
        BACKTEST_TRADING_DETAILS_PATH: trading_details
    }

    # save the backtesting results
    for output_path, data in output_data.items():

        # save the DataFrame using the corresponding file format
        if output_path.suffix == ".parquet":
            data.to_parquet(output_path, index=False)
        else:
            data.to_csv(output_path, index=False)

        print(f"saved {len(data):,} rows: {output_path.name}")

    # reload and verify each saved backtesting result
    for output_path, original_data in output_data.items():

        # reload the saved DataFrame using the corresponding file format
        if output_path.suffix == ".parquet":
            saved_data = pd.read_parquet(output_path)
        else:
            saved_data = pd.read_csv(output_path)

        # verify that the saved DataFrame matches the original
        pd.testing.assert_frame_equal(
            saved_data,
            original_data.reset_index(drop=True),
            check_exact=True
        )

        print(f"{output_path.name}: verified")


def main() -> None:
    """run the complete portfolio backtesting pipeline"""

    # load and verify the test predictions
    test_predictions = load_test_predictions()

    # identify the stock universe and prediction dates
    tickers = sorted(test_predictions["Stock_symbol"].unique())

    prediction_dates = pd.DatetimeIndex(
        test_predictions["trading_date"].unique()
    ).sort_values()

    print(f"stock-day pairs: {len(test_predictions):,}")
    print(f"stocks: {len(tickers)}")
    print(f"prediction dates: {len(prediction_dates):,}")
    print("test predictions: verified")

    # load and verify historical opening prices
    open_prices = load_open_prices(tickers)

    print("\nhistorical opening prices")
    print(f"trading days: {len(open_prices):,}")
    print("opening price data: verified")

    # construct daily holding periods
    holding_periods = build_holding_periods(
        test_predictions,
        open_prices
    )

    print("\nholding-period schedule")
    print(f"holding periods: {len(holding_periods):,}")
    print(f"first execution date: {holding_periods['execution_date'].min():%Y-%m-%d}")
    print(f"last execution date: {holding_periods['execution_date'].max():%Y-%m-%d}")
    print(f"final valuation date: {holding_periods['valuation_date'].max():%Y-%m-%d}")

    # compute realized holding-period returns
    holding_returns = compute_holding_period_returns(
        open_prices,
        holding_periods
    )

    print("holding-period returns: verified")

    # evaluate daily stock-ranking performance
    daily_ranking_results = evaluate_daily_rankings(
        test_predictions,
        top_n=TOP_N
    )

    # summarize daily ranking results
    ranking_summary = summarize_daily_rankings(
        daily_ranking_results,
        prediction_dates
    )

    print("\ndaily ranking results")
    print(ranking_summary.round(4).to_string(index=False))

    # construct daily portfolio weights
    selected_stocks, target_weights = construct_portfolio_weights(
        test_predictions,
        holding_periods,
        tickers,
        top_n=TOP_N
    )

    print("\nportfolio weights: verified")

    # compute gross portfolio returns
    gross_returns_df = compute_gross_portfolio_returns(
        target_weights,
        holding_returns
    )

    # compute pre-rebalancing portfolio weights
    pretrade_weights = compute_pre_rebalancing_weights(
        target_weights,
        holding_returns,
        gross_returns_df
    )

    # compute traded proportions and transaction costs
    traded_proportions_df, transaction_costs_df = compute_transaction_costs(
        target_weights,
        pretrade_weights,
        transaction_cost=TRANSACTION_COST
    )

    print("transaction costs: verified")

    # compute net returns, portfolio values, and dollar transaction costs
    net_returns_df, portfolio_values, transaction_costs_dollars = (
        compute_net_portfolio_returns(
            gross_returns_df,
            transaction_costs_df,
            holding_periods,
            initial_portfolio_value=INITIAL_PORTFOLIO_VALUE
        )
    )

    print("portfolio values: verified")

    # construct the buy-and-hold benchmark
    all_net_returns, all_portfolio_values, benchmark_initial_cost = (
        construct_buy_and_hold_benchmark(
            holding_returns,
            holding_periods,
            net_returns_df,
            portfolio_values,
            transaction_cost=TRANSACTION_COST,
            initial_portfolio_value=INITIAL_PORTFOLIO_VALUE
        )
    )

    print("buy-and-hold benchmark: verified")

    # compute portfolio performance metrics
    performance_summary = compute_performance_metrics(
        all_net_returns,
        all_portfolio_values,
        transaction_costs_dollars,
        benchmark_initial_cost,
        initial_portfolio_value=INITIAL_PORTFOLIO_VALUE
    )

    print("\nportfolio performance results")
    print(performance_summary.round(4).to_string(index=False))

    # summarize the impact of transaction costs
    cost_impact_summary = summarize_transaction_cost_impact(
        gross_returns_df,
        net_returns_df,
        traded_proportions_df,
        transaction_costs_dollars
    )

    print("\ntransaction cost impact")
    print(cost_impact_summary.round(4).to_string())

    # construct daily trading details
    trading_details = build_trading_details(
        gross_returns_df,
        net_returns_df,
        traded_proportions_df,
        transaction_costs_df,
        transaction_costs_dollars
    )

    # save and verify the backtesting results
    print("\nsaving backtesting results")

    save_backtesting_results(
        daily_ranking_results,
        ranking_summary,
        performance_summary,
        cost_impact_summary,
        all_net_returns,
        all_portfolio_values,
        trading_details
    )


if __name__ == "__main__":
    main()