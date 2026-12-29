from pathlib import Path

# project root and raw news file
ROOT = Path(__file__).resolve().parents[1]
NEWS_PATH = ROOT / "data" / "raw" / "nasdaq_exteral_data.parquet"

# path of prices and stock universe
PRICE_PATH = ROOT / "data" / "raw" / "prices.parquet"
STOCK_UNIVERSE_PATH = ROOT / "data" / "processed" / "stock_universe.csv"

# years for which news coverage is considered
NEWS_START_YEAR = 2016
NEWS_END_YEAR = 2021
NEWS_YEARS = list(range(NEWS_START_YEAR, NEWS_END_YEAR + 1))

# a minimum number of headlines per ticker per year required for stock selection
HEADLINE_THRESHOLD = 260