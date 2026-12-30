import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.constants import ALIGNED_PATH, PRICE_PATH, MODEL_DATA_PATH

# define the forecast horizon and feature lookbacks in trading days
HORIZON = 1
PRICE_LOOKBACKS = (1, 5, 20)
VOLUME_LOOKBACK = 20
VOLATILITY_LOOKBACK = 20

# identify each stock-day pair when joining labels and features
KEYS = ["trading_date", "Stock_symbol"]


def load_aligned_data_and_prices() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """load aligned stock-day pairs, adjusted closing prices, and daily trading volume"""

    # load the aligned stock-day pairs and full price history
    aligned_data = pd.read_parquet(ALIGNED_PATH)
    prices = pd.read_parquet(PRICE_PATH)

    # check that trading dates are unique and sorted before shifting prices
    if not prices.index.is_unique:
        raise ValueError("duplicate trading dates found in the price file")

    if not prices.index.is_monotonic_increasing:
        raise ValueError("trading dates must be in chronological order")

    # keep the full history for early lookbacks and the final next-day label
    close_prices = prices.xs("Close", axis=1, level="Price")
    volume = prices.xs("Volume", axis=1, level="Price")

    return aligned_data, close_prices, volume


def build_return_labels(close_prices: pd.DataFrame) -> pd.DataFrame:
    """compute each stock's next-trading-day return and assign it to today's row"""

    # align the next trading day's adjusted close with today's row
    # use -HORIZON to shift the rows of closing prices one upward so that each row contains the next trading day's close (for computing forward returns)
    next_close_prices = close_prices.shift(-HORIZON)

    # compute the return from today's close to the next trading day's close
    return_1d = (next_close_prices - close_prices) / close_prices

    # reshape the return labels to match the stock-day pairs in aligned data
    # rename axis to have same names as the aligned data for consistency, reset the index to turn the trading_date into a column
    # melt the DataFrame to have a long format with columns trading_date, Stock_symbol, and return_1d
    return_labels = (
        return_1d
        .rename_axis(index="trading_date", columns="Stock_symbol")
        .reset_index()
        .melt(id_vars="trading_date", value_name="return_1d")
    )

    return return_labels


def build_price_features(
    close_prices: pd.DataFrame,
    volume: pd.DataFrame
) -> pd.DataFrame:
    """compute trailing returns, relative volume, and volatility through today's close"""

    # compute trailing returns for each lookback in trading days
    features = {}
    for days in PRICE_LOOKBACKS:
        past_close_prices = close_prices.shift(days)
        features[f"trailing_return_{days}d"] = (close_prices - past_close_prices) / past_close_prices

    # compare today's volume with the average over the previous 20 trading days' average
    average_volume = volume.shift(1).rolling(window=VOLUME_LOOKBACK).mean()
    features[f"relative_volume_{VOLUME_LOOKBACK}d"] = volume / average_volume

    # compute the sample standard deviation of the latest 20 daily returns, including today's
    daily_returns = features["trailing_return_1d"]
    features[f"volatility_{VOLATILITY_LOOKBACK}d"] = daily_returns.rolling(window=VOLATILITY_LOOKBACK).std(ddof=1)

    # combine the feature tables side by side and move ticker symbols from columns to rows
    # rename the date and ticker columns to match the join keys in labeled_data
    price_features = (
        pd.concat(features, axis=1)
        .stack(level="Ticker")
        .rename_axis(index=KEYS)
        .reset_index()
    )

    return price_features


def build_model_data(
    aligned_data: pd.DataFrame,
    return_labels: pd.DataFrame,
    price_features: pd.DataFrame
) -> pd.DataFrame:
    """join return labels and price features to each aligned stock-day pair"""

    # keep every aligned stock-day pair and check that the join keys are unique
    labeled_data = aligned_data.merge(
        return_labels,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    # keep all labeled stock-day pairs and check that the join keys are unique in both tables
    model_data = labeled_data.merge(
        price_features,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    # verify that each aligned stock-day pair appears exactly once
    if len(model_data) != len(aligned_data) or model_data.duplicated(KEYS).any():
        raise ValueError("expected one row per aligned stock-day pair")

    # check the return label and all five features for missing or infinite values
    feature_columns = price_features.columns.drop(KEYS).tolist()
    model_columns = ["return_1d", *feature_columns]

    invalid_counts = (~np.isfinite(model_data[model_columns])).sum()
    if invalid_counts.any():
        invalid_columns = invalid_counts[invalid_counts > 0].to_dict()
        raise ValueError(f"missing or infinite values found: {invalid_columns}")
    
    return model_data


def save_model_data(model_data: pd.DataFrame) -> None:
    """save the return labels and price features, then verify the saved row count"""

    # save the table without the pandas row index
    model_data.to_parquet(MODEL_DATA_PATH, index=False)

    # verify the row count using the Parquet file's metadata
    with pq.ParquetFile(MODEL_DATA_PATH) as saved_file:
        if saved_file.metadata.num_rows != len(model_data):
            raise ValueError(f"row count mismatch in {MODEL_DATA_PATH.name}")



def main():
    """build and save next-trading-day return labels and five price features"""

    # load the aligned stock-day pairs and full price history
    aligned_data, close_prices, volume = load_aligned_data_and_prices()
    print(f"stocks: {len(close_prices.columns):,}")
    print(f"trading days: {aligned_data['trading_date'].nunique():,}")

    # compute the next-trading-day label and five features for each stock
    return_labels = build_return_labels(close_prices)
    price_features = build_price_features(close_prices, volume)

    # join the labels and features to the prediction dates and verify the result
    model_data = build_model_data(aligned_data, return_labels, price_features)
    print(f"stock-day pairs verified: {len(model_data):,}")

    save_model_data(model_data)
    print(f"saved {len(model_data):,} rows to {MODEL_DATA_PATH.name}")


if __name__ == "__main__":
    main()