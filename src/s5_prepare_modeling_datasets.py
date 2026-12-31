import pandas as pd
import numpy as np

from src.constants import (
    MODEL_DATA_WITH_SENTIMENT_PATH,
    PRICE_PATH,
    CLASSIFICATION_DATA_PATH
)

# five price-based features
PRICE_FEATURES = [
    "trailing_return_1d",
    "trailing_return_5d",
    "trailing_return_20d",
    "relative_volume_20d",
    "volatility_20d"
]

# news-based features
NEWS_FEATURES = [
    "sentiment_mean",
    "headline_count"
]

# define the feature sets for both models
FEATURE_SETS = {
    "price_only": PRICE_FEATURES,
    "price_news": PRICE_FEATURES + NEWS_FEATURES
}

# define the binary classification target
TARGET = "outperform_1d"

# define the validation years and the start of the held-out test period
VALIDATION_YEARS = [2019, 2020, 2021]
TEST_START = pd.Timestamp("2022-01-01")

# identify each stock-day pair
KEYS = ["trading_date", "Stock_symbol"]


def load_model_data() -> pd.DataFrame:
    """load the model data with daily sentiment from s4"""

    model_data = pd.read_parquet(MODEL_DATA_WITH_SENTIMENT_PATH)

    # verify that the dataset is not empty
    if model_data.empty:
        raise ValueError("model data is empty")

    # verify that each stock-day pair appears only once
    if model_data.duplicated(subset=KEYS).any():
        raise ValueError("duplicate stock-day pairs found")

    return model_data


def build_classification_target(
    model_data: pd.DataFrame
) -> pd.DataFrame:
    """create the binary target using the median next-trading-day return"""

    model_data = model_data.copy()

    # verify that all realized returns are finite
    if not np.isfinite(model_data["return_1d"]).all():
        raise ValueError("missing or infinite next-trading-day returns found")

    # compute the median next-trading-day return across stocks for each prediction date
    # assign the corresponding daily median to every stock-day observation
    model_data["median_return_1d"] = (
        model_data.groupby("trading_date")["return_1d"]
        .transform("median")
    )

    # assign 1 to stocks outperforming the daily median and 0 otherwise
    model_data[TARGET] = (
        model_data["return_1d"] > model_data["median_return_1d"]
    ).astype(int)

    return model_data


def add_target_end_dates(
    model_data: pd.DataFrame
) -> pd.DataFrame:
    """assign the trading date on which each classification target becomes observable"""

    model_data = model_data.copy()

    # load the complete trading calendar from the price data
    trading_dates = pd.read_parquet(PRICE_PATH).index

    # verify that trading dates are unique and sorted
    if not trading_dates.is_unique:
        raise ValueError("duplicate trading dates found in the price file")

    if not trading_dates.is_monotonic_increasing:
        raise ValueError("trading dates must be in chronological order")

    # map each trading date to the following trading date
    next_trading_dates = pd.Series(
        trading_dates[1:],
        index=trading_dates[:-1]
    )

    # assign the target end date to each stock-day observation
    model_data["target_end_date"] = (
        model_data["trading_date"].map(next_trading_dates)
    )

    # verify that every observation has a valid target end date
    if model_data["target_end_date"].isna().any():
        raise ValueError("missing target end dates found")

    if not (model_data["target_end_date"] > model_data["trading_date"]).all():
        raise ValueError("target end dates must occur after prediction dates")

    return model_data


def build_validation_folds(
    model_data: pd.DataFrame
) -> list[dict]:
    """construct expanding-window training and validation datasets"""

    # store the training and validation datasets for each fold
    folds = []

    for year in VALIDATION_YEARS:
        # define the validation period boundaries
        val_start = pd.Timestamp(f"{year}-01-01")
        val_end = pd.Timestamp(f"{year + 1}-01-01")

        # select training observations with targets available before validation
        train_data = model_data.loc[
            (model_data["trading_date"] < val_start)
            & (model_data["target_end_date"] < val_start)
        ].copy()

        # select validation observations with targets contained within validation
        val_data = model_data.loc[
            (model_data["trading_date"] >= val_start)
            & (model_data["trading_date"] < val_end)
            & (model_data["target_end_date"] < val_end)
        ].copy()

        # verify that neither dataset is empty
        if train_data.empty or val_data.empty:
            raise ValueError(f"empty training or validation dataset for {year}")

        # store the fold
        folds.append({
            "validation_year": year,
            "train": train_data,
            "validation": val_data
        })

    return folds


def build_final_split(
    model_data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """construct the final training and held-out test datasets"""

    # construct the final training dataset
    final_train_data = model_data.loc[
        (model_data["trading_date"] < TEST_START)
        & (model_data["target_end_date"] < TEST_START)
    ].copy()

    # construct the held-out test dataset
    test_data = model_data.loc[
        model_data["trading_date"] >= TEST_START
    ].copy()

    # verify that neither dataset is empty
    if final_train_data.empty or test_data.empty:
        raise ValueError("empty final training or test dataset")

    return final_train_data, test_data


def verify_splits(
    folds: list[dict],
    final_train_data: pd.DataFrame,
    test_data: pd.DataFrame
) -> None:
    """verify the chronological boundaries of all validation and test datasets"""

    # verify each expanding-window validation fold
    for fold in folds:
        year = fold["validation_year"]
        train_data = fold["train"]
        val_data = fold["validation"]

        val_start = pd.Timestamp(f"{year}-01-01")
        val_end = pd.Timestamp(f"{year + 1}-01-01")

        # verify that training targets end before validation begins
        if train_data["target_end_date"].max() >= val_start:
            raise ValueError(f"training targets cross the validation boundary for {year}")

        # verify that validation observations and targets stay within the validation period
        if (
            val_data["trading_date"].min() < val_start
            or val_data["target_end_date"].max() >= val_end
        ):
            raise ValueError(f"validation observations cross the period boundaries for {year}")

        # verify that training and validation prediction dates do not overlap
        if train_data["trading_date"].max() >= val_data["trading_date"].min():
            raise ValueError(f"overlapping training and validation dates for {year}")


    # verify that all training targets become observable before the test period
    if final_train_data["target_end_date"].max() >= TEST_START:
        raise ValueError("training targets cross the test boundary")

    # verify that all test observations belong to the test period
    if test_data["trading_date"].min() < TEST_START:
        raise ValueError("test observations found before the test period")

    # verify that training and test prediction dates do not overlap
    if final_train_data["trading_date"].max() >= test_data["trading_date"].min():
        raise ValueError("overlapping training and test dates")


def verify_model_data(
    model_data: pd.DataFrame
) -> None:
    """verify feature quality, classification targets, and potential target leakage"""

    # verify that each stock-day pair appears only once
    if model_data.duplicated(subset=KEYS).any():
        raise ValueError("duplicate stock-day pairs found")

    # verify that all selected features exist in the model dataset
    all_features = FEATURE_SETS["price_news"]
    missing_features = set(all_features) - set(model_data.columns)

    if missing_features:
        raise ValueError(f"missing features: {sorted(missing_features)}")

    # check for missing or infinite feature values
    invalid_counts = (~np.isfinite(model_data[all_features])).sum()

    if invalid_counts.any():
        invalid_features = invalid_counts[invalid_counts > 0].to_dict()
        raise ValueError(f"missing or infinite feature values: {invalid_features}")

    # verify that the classification target contains only binary values
    if not model_data[TARGET].isin([0, 1]).all():
        raise ValueError("classification targets must be either 0 or 1")

    # verify that the classification targets match the median-based rule
    expected_targets = (
        model_data["return_1d"] > model_data["median_return_1d"]
    ).astype(int)

    if not model_data[TARGET].eq(expected_targets).all():
        raise ValueError("classification targets do not match the median-based rule")

    # verify that neither feature set includes future information
    excluded_features = [
        "return_1d",
        "median_return_1d",
        TARGET,
        "target_end_date"
    ]

    for name, features in FEATURE_SETS.items():
        if set(features).intersection(excluded_features):
            raise ValueError(f"target leakage found in {name}")


def save_classification_data(
    model_data: pd.DataFrame
) -> None:
    """save the classification model data and verify the saved dataset"""

    # save the model data without the pandas row index
    model_data.to_parquet(CLASSIFICATION_DATA_PATH, index=False)

    # reload the saved dataset
    saved_data = pd.read_parquet(CLASSIFICATION_DATA_PATH)

    # verify that the saved dataset matches the original exactly
    pd.testing.assert_frame_equal(saved_data, model_data, check_exact=True)


def main():
    """prepare and verify the classification modeling dataset"""

    # load the model data from s4
    model_data = load_model_data()
    print(f"stock-day pairs: {len(model_data):,}")
    print(f"stocks: {model_data['Stock_symbol'].nunique():,}")
    print(f"trading days: {model_data['trading_date'].nunique():,}")

    # construct the classification target and assign target end dates
    model_data = build_classification_target(model_data)
    model_data = add_target_end_dates(model_data)

    # verify the classification model data
    verify_model_data(model_data)
    print("classification model data: verified")

    # report the overall class distribution
    class_distribution = model_data[TARGET].value_counts(normalize=True).sort_index() * 100

    print(f"class 0: {class_distribution[0]:.2f}%")
    print(f"class 1: {class_distribution[1]:.2f}%")

    # construct the expanding-window validation folds
    folds = build_validation_folds(model_data)

    # construct the final training and test datasets
    final_train_data, test_data = build_final_split(model_data)

    # verify the chronological boundaries
    verify_splits(folds, final_train_data, test_data)

    # report the verified validation folds
    for fold in folds:
        print(f"\nvalidation year: {fold['validation_year']}")
        print(f"training observations: {len(fold['train']):,}")
        print(f"validation observations: {len(fold['validation']):,}")

    # report the verified final training and test datasets
    excluded_count = len(model_data) - len(final_train_data) - len(test_data)

    print(f"\nfinal training observations: {len(final_train_data):,}")
    print(f"test observations: {len(test_data):,}")
    print(f"excluded observations: {excluded_count:,}")
    print("chronological splits: verified")

    # save and verify the complete classification model data
    save_classification_data(model_data)

    print(f"\nsaved and verified {len(model_data):,} stock-day pairs")
    print(f"columns: {model_data.shape[1]}")
    print(f"output file: {CLASSIFICATION_DATA_PATH.name}")


if __name__ == "__main__":
    main()