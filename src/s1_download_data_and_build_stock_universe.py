from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq
import yfinance as yf
from huggingface_hub import HfFileSystem

from src.constants import (
    NEWS_PATH,
    PRICE_PATH,
    STOCK_UNIVERSE_PATH,
    NEWS_START_YEAR,
    NEWS_END_YEAR,
    NEWS_YEARS,
    NEWS_HEADLINE_THRESHOLD
)

# define the batch size for processing headlines to limit memory usage
NEWS_BATCH_SIZE = 50_000

# define the columns for the headlines
HEADLINE_COLUMNS = ["Date", "Stock_symbol", "Article_title"]

# define the Hugging Face path to download the stock news dataset
NEWS_HF_PATH = f"datasets/beachside1234/FNSPID/Stock_news/{NEWS_PATH.name}"

# include January 31, 2024 since yfinance excludes the end date
PRICE_START = "2015-01-01"
PRICE_END = "2024-02-01" # exclusive

def download_news() -> Path:
    """download the raw news dataset if needed and return its local path"""
    if NEWS_PATH.is_file():
        print(f"FNSPID found at {NEWS_PATH}")
        return NEWS_PATH

    NEWS_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"FNSPID not found at {NEWS_PATH}, starting download...")
    
    # download to a temporary folder so an interrupted download can be retried
    with TemporaryDirectory(dir=NEWS_PATH.parent) as temp_dir:
        temp_path = Path(temp_dir) / NEWS_PATH.name
        fs = HfFileSystem()
        fs.get_file(NEWS_HF_PATH, str(temp_path))
        temp_path.replace(NEWS_PATH)
    
    print(f"FNSPID has been downloaded to {NEWS_PATH}")
    return NEWS_PATH

def count_annual_headlines(news_path: Path) -> pd.DataFrame:
    """count each headline once per ticker and date, then summarize by year"""
    # count headlines for each (ticker, year) pair
    annual_counts = Counter()

    # track duplicates across batches
    seen_articles = set()

    # define a variable for tracking the number of rows read
    rows_read = 0

    # use pyarrow's ParquetFile to iterate over batches of news articles
    with pq.ParquetFile(news_path) as news_file:
        # iterate over batches of news articles (50000 rows per batch) and use specified columns for headline counting
        for batch in news_file.iter_batches(batch_size=NEWS_BATCH_SIZE, columns=HEADLINE_COLUMNS):

            # convert into a pandas DataFrame
            df = batch.to_pandas()

            # increment the number of rows read by the length of the current batch
            rows_read += len(df)

            if rows_read % 1_000_000 == 0:
                print(f"{rows_read:,}/{news_file.metadata.num_rows:,} rows read")

            # extract dates from the "Date" column
            # take the first 10 characters (YYYY-MM-DD) and convert invalid or missing dates to NaT
            dates = pd.to_datetime(df["Date"].str[:10], format="%Y-%m-%d", errors="coerce")

            # extract tickers from the "Stock_symbol" column
            # fill missing values with empty strings, trim surrounding whitespace, and convert to uppercase
            tickers = df["Stock_symbol"].fillna("").str.strip().str.upper()

            # extract headlines from the "Article_title" column
            # fill missing values with empty strings, collapse extra whitespace, trim surrounding whitespace, and ignore case
            headlines = (
                df["Article_title"]
                .fillna("")
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
                .str.casefold()
            )

            # define valid rows from between 2016-2021 that have non-missing dates, non-empty tickers, and non-empty headlines
            valid = (
                dates.dt.year.between(NEWS_START_YEAR, NEWS_END_YEAR)
                & tickers.ne("")
                & headlines.ne("")
            )

            # iterate every valid combination of ticker, date, and headline
            for ticker, date, headline in zip(tickers[valid], dates[valid], headlines[valid]):
                # define a unique key
                key = (ticker, date, headline)

                # skip headlines already counted for this ticker and date
                if key in seen_articles:
                    continue

                # if the current key is new, add it to the seen_articles set and increment the annual count for the corresponding ticker and year
                seen_articles.add(key)
                annual_counts[ticker, date.year] += 1

    # stop if no headlines passed the filters
    if not annual_counts:
        raise ValueError("no valid headlines found in the selection period")
    
    # convert each (ticker, year) pair into a row index and a column label
    # .unstack() puts tickers in rows and years in columns
    annual_counts_df = pd.Series(annual_counts).unstack(fill_value=0)

    # include every year in the selection period and fill missing years with zeros
    annual_counts_df = annual_counts_df.reindex(columns=NEWS_YEARS, fill_value=0)
    annual_counts_df.index.name = "ticker"
    annual_counts_df.columns.name = "year"

    return annual_counts_df


def select_news_candidates(
        annual_counts_df: pd.DataFrame,
        threshold: int = NEWS_HEADLINE_THRESHOLD
) -> pd.DataFrame:
    """keep tickers with at least the required number of headlines in every year"""

    # check whether each ticker meets the threshold in every year
    meets_threshold = annual_counts_df.ge(threshold).all(axis=1)

    # extract qualifying tickers and their annual headline counts
    candidates = annual_counts_df.loc[meets_threshold].copy()

    return candidates


def select_equity_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    """keep tickers that Yahoo Finance classifies as equities"""

    # look up the security type for each ticker that passed the news threshold
    quote_types = {}

    # iterate each ticker
    for ticker in candidates.index:
        try:
            quote_types[ticker] = yf.Ticker(ticker).info.get("quoteType")
        except Exception as error:
            print(f"lookup failed for {ticker}: {error}")
            quote_types[ticker] = None

    # keep tickers that yfinance classifies as equities
    quote_type_series = pd.Series(quote_types, name="quote_type")
    is_equity = quote_type_series.eq("EQUITY")
    equity_candidates = candidates.loc[is_equity].copy()

    # show the security type for each excluded ticker
    if (~is_equity).any():
        print(quote_type_series.loc[~is_equity].to_frame())
    return equity_candidates

def download_prices(tickers: list[str]) -> pd.DataFrame:
    """download adjusted daily prices and trading volume for the selected tickers"""

    if not tickers:
        raise ValueError("no tickers supplied for the price download")

    # download daily prices and volume
    # group by ticker and adjust open, high, low, close prices for splits and dividends
    # show the progress bar
    prices = yf.download(
        tickers=tickers,
        start=PRICE_START,
        end=PRICE_END,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=True
    )

    # stop if the download returns no rows or all values are missing
    if prices is None or prices.empty or prices.isna().all().all():
        raise RuntimeError("downloaded price data is empty or contains only NaN values")

    return prices

def select_stock_universe(
        equity_candidates: pd.DataFrame,
        prices: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """keep equities with at least one adjusted closing price and return their daily prices"""

    # extract adjusted closing prices for all requested tickers
    # use .xs to extract the "Close" prices for all tickers along the "Price" level of the multi-index columns
    tickers = equity_candidates.index
    close_prices = prices.xs("Close", axis=1, level="Price").reindex(columns=tickers)

    # take tickers with at least one adjusted closing price during the download period
    has_prices = close_prices.notna().any()

    # identify tickers with no adjusted closing prices during the download period
    missing_tickers = tickers[~has_prices].tolist()

    if missing_tickers:
        print(f"tickers with no closing prices: {missing_tickers}")

    # keep qualifying stocks and their annual headline counts
    stock_universe = equity_candidates.loc[has_prices].copy()

    if stock_universe.empty:
        raise ValueError("no equities have adjusted closing prices")
    
    # take all price and volume columns for the selected stocks
    filtered_prices = prices.loc[:, stock_universe.index.tolist()].copy()

    return stock_universe, filtered_prices


def save_stock_universe_and_prices(
        stock_universe: pd.DataFrame,
        filtered_prices: pd.DataFrame
) -> None:
    """save the selected tickers and daily prices, then verify both files"""

    # check price table includes exactly the selected tickers
    # .get_level_values("Ticker") returns all tickers in the price table, including duplicates
    price_tickers = filtered_prices.columns.get_level_values("Ticker").unique()
    if set(price_tickers) != set(stock_universe.index):
        raise ValueError("price tickers do not match the stock universe")

    # save the ticker symbols as a single column named "ticker"
    # create a directory for saving the stock universe CSV file
    # convert the index to a DataFrame with a single column named "ticker"
    STOCK_UNIVERSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    expected_tickers = stock_universe.index.to_frame(index=False, name="ticker")
    expected_tickers.to_csv(STOCK_UNIVERSE_PATH, index=False)

    # save adjusted daily prices and trading volume
    PRICE_PATH.parent.mkdir(parents=True, exist_ok=True)
    filtered_prices.to_parquet(PRICE_PATH)

    # reload and verify the ticker list
    saved_tickers = pd.read_csv(STOCK_UNIVERSE_PATH)
    pd.testing.assert_frame_equal(saved_tickers, expected_tickers)

    # reload prices and match the date index's time unit before comparing prices
    saved_prices = pd.read_parquet(PRICE_PATH)
    expected_prices = filtered_prices.copy()
    expected_prices.index = expected_prices.index.as_unit(saved_prices.index.unit, round_ok=False)
    pd.testing.assert_frame_equal(saved_prices, expected_prices)


def main():
    """build the stock universe and save the selected tickers and daily prices"""

    # download the news file if needed and count headlines by ticker and year
    news_path = download_news()
    annual_counts_df = count_annual_headlines(news_path)
    print(f"tickers with at least one valid headline: {len(annual_counts_df):,}")

    # select tickers that meet the annual headline threshold
    candidates = select_news_candidates(annual_counts_df)
    print(f"tickers with at least {NEWS_HEADLINE_THRESHOLD} headlines every year: {len(candidates):,}")

    # keep tickers that yfinance classifies as equities
    equity_candidates = select_equity_candidates(candidates)
    print(f"tickers classified as equities: {len(equity_candidates):,}")

    # download daily prices and trading volume
    tickers = equity_candidates.index.tolist()
    print(f"tickers requested: {len(tickers):,}")
    prices = download_prices(tickers)
    print(f"trading dates: {len(prices):,}")

    # build the final stock universe and check closing price coverage
    stock_universe, filtered_prices = select_stock_universe(equity_candidates, prices)
    print(f"stocks in the final universe: {len(stock_universe):,}")

    close_prices = filtered_prices.xs("Close", axis=1, level="Price")
    missing_prices = close_prices.loc["2016":"2023"].isna().sum().sum()
    print(f"missing closing prices during 2016-2023: {missing_prices}")

    # report the saved files after both verification checks pass
    save_stock_universe_and_prices(stock_universe, filtered_prices)
    print(f"saved {len(stock_universe):,} tickers to {STOCK_UNIVERSE_PATH}")
    print(f"saved {len(filtered_prices):,} trading dates to {PRICE_PATH}")


if __name__ == "__main__":
    main()