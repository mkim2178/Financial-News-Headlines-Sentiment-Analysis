import pandas as pd
import pyarrow.parquet as pq

from src.constants import (
    NEWS_PATH,
    PRICE_PATH,
    STOCK_UNIVERSE_PATH,
    NEWS_BATCH_SIZE,
    HEADLINE_COLUMNS
)

# define the start and end year for training and testing
STUDY_START_YEAR = 2016
STUDY_END_YEAR = 2023

# January 4, requires headlines from December 31, 2015, outside the study period
MODEL_START_DATE = "2016-01-05"

# December 18 requires a full weekend of news, but coverage ends on December 16
MODEL_END_DATE = "2023-12-15"

# define the path for saving aligned data and cleaned headlines
PROCESSED_DIR = STOCK_UNIVERSE_PATH.parent
ALIGNED_PATH = PROCESSED_DIR / "daily_prices_and_news_counts.parquet"
HEADLINES_PATH = PROCESSED_DIR / "clean_headlines.parquet"

def load_tickers_and_close_prices() -> tuple[list[str], pd.DataFrame]:
    """load the selected tickers and their daily adjusted closing prices"""
    # load stock universe and prices
    stock_universe = pd.read_csv(STOCK_UNIVERSE_PATH)
    tickers = stock_universe["ticker"].tolist()

    # note that .xs selects the adjusted closing price for each ticker (level="Price" specifies the column level to select from)
    prices = pd.read_parquet(PRICE_PATH)
    close_prices = prices.xs("Close", axis=1, level="Price")

    # check that both files contain the same tickers
    missing = sorted(set(tickers) - set(close_prices.columns))
    extra = sorted(set(close_prices.columns) - set(tickers))

    if missing or extra:
        raise ValueError(f"ticker mismatch: missing from prices={missing}, extra in prices={extra}")

    # check that each ticker appears once in each table
    if stock_universe["ticker"].duplicated().any() or close_prices.columns.has_duplicates:
        raise ValueError("duplicate tickers found in the stock universe or closing price columns")

    # check that trading dates are unique and sorted from earliest to latest
    trading_dates = close_prices.index

    # check that trading dates are unique and sorted in ascending order
    if trading_dates.has_duplicates:
        raise ValueError("duplicate trading dates found in the price file")

    if not trading_dates.is_monotonic_increasing:
        raise ValueError("trading dates must be in ascending order")
    
    return tickers, close_prices


def load_news(tickers: list[str]) -> pd.DataFrame:
    """load news for the selected tickers in batches"""

    # read only the columns we need and filter each batch to the selected tickers
    news_batches = []

    # iterate through the news data in batches
    with pq.ParquetFile(NEWS_PATH) as news_file:
        # set batch size as NEWS_BATCH_SIZE rows per iteration while using only the necessary columns
        for batch in news_file.iter_batches(batch_size=NEWS_BATCH_SIZE, columns=HEADLINE_COLUMNS):

            # convert into a pandas DataFrame
            df = batch.to_pandas()

            # standardize ticker symbols by filling missing values, stripping whitespace, and converting to uppercase
            df["Stock_symbol"] = df["Stock_symbol"].fillna("").str.strip().str.upper()

            # filter the df to include only the selected tickers
            selected = df.loc[df["Stock_symbol"].isin(tickers)].copy()
            news_batches.append(selected)

    # concatenate every filtered news batch into a single DataFrame
    news = pd.concat(news_batches, ignore_index=True)

    return news


def select_study_news(news: pd.DataFrame) -> pd.DataFrame:
    """parse publication times in UTC and keep headlines from the study period"""

    # parse publication times in UTC and keep the original Date column for comparison
    # convert to datetime in UTC and fill any parsing errors with NaT
    published_at = pd.to_datetime(news["Date"], utc=True, errors="coerce")

    # report how many rows cannot be assigned to a publication date
    invalid_count = published_at.isna().sum()
    if invalid_count:
        print(f"missing or invalid timestamps: {invalid_count:,}")

    # keep headlines published during the study period
    in_study_period = published_at.dt.year.between(STUDY_START_YEAR, STUDY_END_YEAR)
    study_news = news.loc[in_study_period].copy()
    study_news["published_at"] = published_at.loc[in_study_period]

    if study_news.empty:
        raise ValueError("no valid news found in the study period")

    return study_news


def assign_trading_dates(
    study_news: pd.DataFrame,
    trading_dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """assign each headline to the first trading day after its recorded UTC date"""

    study_news = study_news.copy()

    # normalize and remove the time zone information
    study_news["news_date"] = study_news["published_at"].dt.normalize().dt.tz_localize(None)

    # side="right" skips the news date itself, even when it is a trading day
    positions = trading_dates.searchsorted(study_news["news_date"], side="right")

    # check each headline has a trading date after its news date
    if (positions == len(trading_dates)).any():
        raise ValueError("some headlines fall beyond the available trading dates")

    # assign the corresponding trading date to each news headline
    study_news["trading_date"] = trading_dates.take(positions)

    # verify that every assigned trading date comes after the news date
    if not study_news["trading_date"].gt(study_news["news_date"]).all():
        raise ValueError("some headlines were assigned on or before their news date")

    return study_news


def clean_headlines(study_news: pd.DataFrame) -> pd.DataFrame:
    """keep the earliest copy of each headline per ticker and trading day"""

    study_news = study_news.copy()

    # maintain the original title and create a normalized key for comparison
    # same rule from s1: normalize whitespace, strip leading/trailing spaces, and convert to lowercase
    study_news["headline_key"] = (
        study_news["Article_title"]
        .fillna("")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
    )

    # remove missing or blank headlines before checking for duplicates
    blank = study_news["headline_key"].eq("")

    # sort by publication date, keep the earliest copy of each headline for each ticker and trading day
    # kind="stable" ensures that if timestamps tie, preserve the order from the source file
    clean_news = (
        study_news.loc[~blank]
        .sort_values("published_at", kind="stable")
        .drop_duplicates(subset=["Stock_symbol", "trading_date", "headline_key"])
        .copy()
    )

    return clean_news


def count_daily_headlines(clean_news: pd.DataFrame) -> pd.DataFrame:
    """count headlines for each ticker and trading day"""

    # group the cleaned news by trading date and ticker, then count rows in each group
    # rename the resulting series to "headline_count" and reset the index to get a DataFrame
    daily_news_counts = (
        clean_news.groupby(["trading_date", "Stock_symbol"])
        .size()
        .rename("headline_count")
        .reset_index()
    )

    return daily_news_counts


def select_model_dates(trading_dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """select the trading dates used by both the price-only and price-plus-news models"""

    # include both the first and last prediction dates
    model_dates = trading_dates[
        (trading_dates >= MODEL_START_DATE) & (trading_dates <= MODEL_END_DATE)
    ]

    if model_dates.empty:
        raise ValueError("no trading dates found in the modeling period")

    return model_dates


def reshape_daily_prices(
        close_prices: pd.DataFrame,
        model_dates: pd.DatetimeIndex,
        tickers: list[str]
) -> pd.DataFrame:
    """return one adjusted closing price per ticker and prediction date"""

    # extract the modeling dates and tickers, then rename axes into "trading_date" and "Stock_symbol"
    # reset the index and .melt to transform the DataFrame from wide to long format
    daily_prices = (
        close_prices.loc[model_dates, tickers]
        .rename_axis(index="trading_date", columns="Stock_symbol")
        .reset_index()
        .melt(id_vars="trading_date", value_name="adjusted_close")
    )

    # stop if any selected ticker is missing a closing price during the modeling period
    if daily_prices["adjusted_close"].isna().any():
        raise ValueError("missing adjusted closing prices during the modeling period")

    return daily_prices


def align_news_and_prices(
        daily_prices: pd.DataFrame,
        daily_news_counts: pd.DataFrame
) -> pd.DataFrame:
    """match daily headline counts to prices for each ticker and trading day"""

    # merge daily prices with news data on trading_date and Stock_symbol
    # keep every price row, including ticker-days with no matching headlines
    # verify that each ticker-date pair appears at most once in each table
    aligned_data = daily_prices.merge(
        daily_news_counts,
        on=["trading_date", "Stock_symbol"],
        how="left",
        validate="one_to_one"
    )

    # assign a count of zero when a ticker has no matching headlines that day
    aligned_data["headline_count"] = aligned_data["headline_count"].fillna(0).astype("int64")

    return aligned_data


def verify_alignment(
        aligned_data: pd.DataFrame,
        clean_news: pd.DataFrame,
        model_dates: pd.DatetimeIndex,
        tickers: list[str]
) -> pd.DataFrame:
    """verify daily prices and headline counts, then return headlines in the modeling period"""

    # keep only headlines assigned to trading days in the modeling period
    model_news = clean_news.loc[clean_news["trading_date"].isin(model_dates)].copy()

    # check the row count and look for duplicate ticker-date pairs
    keys = ["trading_date", "Stock_symbol"]

    if len(aligned_data) != len(model_dates) * len(tickers):
        raise ValueError("unexpected number of ticker-date pairs")

    if aligned_data.duplicated(keys).any():
        raise ValueError("duplicate ticker-date pairs found in the aligned data")

    # verify that every expected ticker-date pair appears in the aligned data
    expected_pairs = pd.MultiIndex.from_product([model_dates, tickers], names=keys)
    actual_pairs = pd.MultiIndex.from_frame(aligned_data[keys])

    if not expected_pairs.difference(actual_pairs).empty:
        raise ValueError("some expected ticker-date pairs are missing")

    # count headlines directly from the cleaned news and compare each ticker-date pair
    expected_counts = model_news.groupby(keys).size()
    actual_counts = aligned_data.set_index(keys)["headline_count"]

    if not expected_counts.index.isin(actual_counts.index).all():
        raise ValueError("some headlines have no matching ticker-date pair in the aligned data")

    if not actual_counts.eq(expected_counts.reindex(actual_counts.index, fill_value=0)).all():
        raise ValueError("daily headline counts do not match the cleaned news")

    return model_news


def save_aligned_data_and_headlines(
        aligned_data: pd.DataFrame,
        model_news: pd.DataFrame
) -> None:
    """save daily prices, headline counts, and cleaned headlines, then verify row counts"""

    # create a directory
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # save both tables without the pandas row index
    aligned_data.to_parquet(ALIGNED_PATH, index=False)
    model_news.to_parquet(HEADLINES_PATH, index=False)

    # verify the row counts using each Parquet file's metadata
    for path, table in [(ALIGNED_PATH, aligned_data), (HEADLINES_PATH, model_news)]:
        with pq.ParquetFile(path) as saved_file:
            saved_rows = saved_file.metadata.num_rows

            if saved_rows != len(table):
                raise ValueError(f"row count mismatch in {path.name}")



def main():
    """clean headlines and align daily news counts with adjusted closing prices"""

    # load the selected stocks and their trading dates
    tickers, close_prices = load_tickers_and_close_prices()
    trading_dates = close_prices.index
    print(f"stocks in the universe: {len(tickers):,}")

    # load news, select the study period, and assign trading dates
    news = load_news(tickers)
    study_news = select_study_news(news)
    study_news = assign_trading_dates(study_news, trading_dates)

    # clean headlines and count them by ticker and trading day
    clean_news = clean_headlines(study_news)
    daily_news_counts = count_daily_headlines(clean_news)
    print(f"headlines remaining after cleaning: {len(clean_news):,}")

    # select the prediction dates and join headline counts to prices
    model_dates = select_model_dates(trading_dates)
    daily_prices = reshape_daily_prices(close_prices, model_dates, tickers)
    aligned_data = align_news_and_prices(daily_prices, daily_news_counts)

    # verify the alignment and keep headlines in the modeling period
    model_news = verify_alignment(aligned_data, clean_news, model_dates, tickers)
    print(f"trading days: {len(model_dates):,}")
    print(f"ticker-day pairs verified: {len(aligned_data):,}")
    print(f"headlines in the modeling period: {len(model_news):,}")

    # report both files after the row counts pass verification
    save_aligned_data_and_headlines(aligned_data, model_news)
    print(f"saved {len(aligned_data):,} rows to {ALIGNED_PATH.name}")
    print(f"saved {len(model_news):,} rows to {HEADLINES_PATH.name}")


if __name__ == "__main__":
    main()
