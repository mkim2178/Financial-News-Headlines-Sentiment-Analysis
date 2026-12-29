from collections import Counter
from src.s1_download_news import download_news
from src.constants import (
    HEADLINE_THRESHOLD,
    NEWS_END_YEAR,
    NEWS_START_YEAR,
    NEWS_YEARS,
    PRICE_PATH,
    STOCK_UNIVERSE_PATH
)

import pandas as pd
import pyarrow.parquet as pq
import yfinance as yf

# a size of batch to read the raw news file in chunks to reduce RAM usage
NEWS_BATCH_SIZE = 50_000

# a list of columns to read from the news data for headline counting
HEADLINE_COLUMNS = ["Date", "Stock_symbol", "Article_title"]

# include 2015 for 252-day momentum and January 2024 for forward returns
PRICE_START = "2015-01-01"
PRICE_END = "2024-02-01" # exclusive


def count_annual_headlines(news_path):
    """count headlines by ticker and year, remove same-day duplicates"""
    
    # count headline records for each (ticker, year) pair
    annual_counts = Counter()

    # a set of (ticker, date, headline) combinations that were counted
    seen = set()

    # a number of rows processed 
    read = 0

    # a number of rows that pass the filters before deduplication 
    valid_rows = 0

    # use pyarrow's ParquetFile to read the news data in chunks
    with pq.ParquetFile(news_path) as news_file:

        # each iteration reads up to 50,000 rows from selected columns
        for batch in news_file.iter_batches(batch_size=NEWS_BATCH_SIZE, columns=HEADLINE_COLUMNS):

            # convert the batch into a pandas DataFrame
            df = batch.to_pandas()

            # extract dates by taking the first 10 characters from "Date"
            # format: YYYY-MM-DD, convert invalid dates to NaT
            dates = pd.to_datetime(df["Date"].str[:10], format="%Y-%m-%d", errors="coerce")

            # extract tickers (fill missing values with empty string, strip whitespace, and convert to uppercase)
            tickers = df["Stock_symbol"].fillna("").str.strip().str.upper()

            # extract headlines (fill missing values with empty string, normalize whitespace, strip, and convert to lowercase)
            # .casefold() -> stronger normalization for case-insensitive comparison, handles more Unicode characters than .lower()
            headlines = (
                df["Article_title"]
                .fillna("")
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
                .str.casefold()
            )

            # filter rows with a valid date, ticker, and nonempty headline
            valid = (
                dates.dt.year.between(NEWS_START_YEAR, NEWS_END_YEAR)
                & tickers.ne("")
                & headlines.ne("")
            )

            # increment the count of valid rows for current batch
            valid_rows += int(valid.sum())


            # iterate (ticker, date, headline) combinations for valid rows
            for ticker, date, headline in zip(tickers[valid], dates[valid], headlines[valid]):
                comb = (ticker, date, headline)

                # if the current combination has already been seen, skip it
                if comb in seen:
                    continue

                # otherwise, add it to the set of seen combinations and increment the annual count
                seen.add(comb)
                annual_counts[ticker, date.year] += 1

            # increment the count of rows that has been read
            read += len(df)

            # print progress for every 1,000,000 rows read
            if read % 1_000_000 == 0:
                print(f"Processed {read} rows, valid {valid_rows:,} rows")

        print(f"FINISHED READING ALL {read:,} NEWS DATA")


    # if no valid rows were found, raise a ValueError
    if not annual_counts:
        raise ValueError(
            f"no valid headlines found in the selected years: {NEWS_START_YEAR}-{NEWS_END_YEAR}"
        )

    # convert the annual_counts Counter into a pandas DataFrame
    # each row represents a ticker and each column represents a year
    # the value in each cell represents the number of headlines for that ticker in that year
    annual_counts_df = pd.Series(annual_counts).unstack(fill_value=0)
    annual_counts_df = annual_counts_df.reindex(columns=NEWS_YEARS, fill_value=0)
    annual_counts_df.index.name = "ticker"
    annual_counts_df.columns.name = "year"

    return annual_counts_df


def select_news_candidates(annual_counts_df, threshold=HEADLINE_THRESHOLD):
    """select tickers with at least the required headline count in every year"""

    # check every year across each ticker's row to ensure it meets the headline threshold
    meets_threshold = annual_counts_df.ge(threshold).all(axis=1)
    candidates = annual_counts_df.loc[meets_threshold].copy()

    return candidates


def select_equity_candidates(candidates):
    """keep tickers that yfinance classifies as EQUITY
    
    skip tickers if the lookup fails or yfinance returns no quote type
    """

    # a list to store equity tickers
    equity_tickers = []

    for ticker in candidates.index:
        # skip failed lookups because the ticker's security type is unknown
        try:
            quote_type = yf.Ticker(ticker).info.get("quoteType")
        except Exception as error:
            print(f"skipping {ticker} because the quote type lookup failed: {error}")
            continue

        # if quote type is "EQUITY", add it to the list of equity tickers
        if quote_type == "EQUITY":
            equity_tickers.append(ticker)

    equity_candidates = candidates.loc[equity_tickers].copy()
    return equity_candidates


def download_prices(tickers, start=PRICE_START, end=PRICE_END):
    """download daily adjusted prices and volume for the requested tickers."""

    if len(tickers) == 0:
        raise ValueError("no tickers supplied for the price download")

    print(f"Download daily prices for {len(tickers)} tickers")

    # download daily prices and volume, grouped by ticker
    # adjust open, high, low, and close prices for splits and dividends
    prices = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=True
    )

    # stop if the entire download returned no data
    if prices is None or prices.empty or prices.isna().all().all():
        raise RuntimeError("the price download returned no data")

    return prices


def select_stock_universe(equity_candidates, prices):
    """exclude tickers with no adjusted closing prices in the requested date range

    keep tickers with at least one adjusted closing price, even if some dates are missing.
    """

    # 1. extract the ticker symbols from the index of equity_candidates
    # 2. select "Close" from the second level of the column labels to get each ticker's adjusted closing prices
    # 3. reorder the columns to match equity_candidates and add all-NaN columns for tickers missing from the download
    # 4. the resulting DataFrame has dates as the index, tickers as columns, and adjusted closing prices as values.
    tickers = equity_candidates.index
    close_prices = prices.xs("Close", axis=1, level=1).reindex(columns=tickers)

    # identify tickers with at least one adjusted closing price
    has_prices = close_prices.notna().any()

    # report tickers with no adjusted closing prices
    missing_tickers = has_prices.index[~has_prices].tolist()
    if missing_tickers:
        print(f"excluding tickers with no adjusted closing prices: {missing_tickers}")

    # define the stock universe
    stock_universe = equity_candidates.loc[has_prices].copy()

    if stock_universe.empty:
        raise ValueError("no equities have adjusted closing prices")

    # keep all price and volume columns for the selected stocks
    selected_tickers = stock_universe.index.tolist()
    filtered_prices = prices.loc[:, selected_tickers].copy()

    return stock_universe, filtered_prices


def main():

    # count annual headlines using the local news file from stage 1
    news_path = download_news()
    annual_counts_df = count_annual_headlines(news_path)

    # select tickers that meet the annual headline threshold
    candidates = select_news_candidates(annual_counts_df)
    print(f"Tickers meeting the news threshold: {len(candidates)}")

    # keep tickers that yfinance classifies as equities
    equity_candidates = select_equity_candidates(candidates)
    print(f"Tickers classified as equities: {len(equity_candidates)}")

    # download daily prices and exclude equities with no adjusted closing prices
    tickers = equity_candidates.index.tolist()
    prices = download_prices(tickers)
    stock_universe, filtered_prices = select_stock_universe(equity_candidates, prices)
    print(f"Stocks in the final universe: {len(stock_universe)}")

    # save daily prices and volume for the selected stocks
    PRICE_PATH.parent.mkdir(parents=True, exist_ok=True)
    filtered_prices.to_parquet(PRICE_PATH)
    print(f"saved daily prices to {PRICE_PATH}")

    # save only the ticker symbols to the stock universe CSV
    STOCK_UNIVERSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    stock_universe.index.to_frame(index=False).to_csv(STOCK_UNIVERSE_PATH, index=False)
    print(f"saved {len(stock_universe)} tickers to {STOCK_UNIVERSE_PATH}")


if __name__ == "__main__":
    main()