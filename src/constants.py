from pathlib import Path

# project root directory
ROOT = Path(__file__).resolve().parents[1]

# define paths for the raw data and the final stock universe
NEWS_PATH = ROOT / "data" / "raw" / "nasdaq_exteral_data.parquet"
PRICE_PATH = ROOT / "data" / "raw" / "prices.parquet"
STOCK_UNIVERSE_PATH = ROOT / "data" / "processed" / "stock_universe.csv"

# define paths for aligned data and cleaned news headlines data
PROCESSED_DIR = STOCK_UNIVERSE_PATH.parent
ALIGNED_PATH = PROCESSED_DIR / "daily_prices_and_news_counts.parquet"
HEADLINES_PATH = PROCESSED_DIR / "clean_headlines.parquet"
MODEL_DATA_PATH = PROCESSED_DIR / "return_labels_and_price_features.parquet"

# define paths for FinBERT title scores and model data with daily sentiment
TITLE_SCORES_PATH = PROCESSED_DIR / "finbert_title_scores.parquet"
MODEL_DATA_WITH_SENTIMENT_PATH = PROCESSED_DIR / "model_data_with_sentiment.parquet"

# define the path for the classification model data
CLASSIFICATION_DATA_PATH = PROCESSED_DIR / "classification_model_data.parquet"

# define paths for classification model evaluation results and predictions
VALIDATION_RESULTS_PATH = PROCESSED_DIR / "validation_results.parquet"
VALIDATION_SUMMARY_PATH = PROCESSED_DIR / "validation_summary.csv"
TEST_RESULTS_PATH = PROCESSED_DIR / "test_results.csv"
TEST_PREDICTIONS_PATH = PROCESSED_DIR / "test_predictions.parquet"

# define paths for portfolio backtesting results
DAILY_RANKING_RESULTS_PATH = PROCESSED_DIR / "daily_ranking_results.parquet"
RANKING_SUMMARY_PATH = PROCESSED_DIR / "ranking_summary.csv"
BACKTEST_PERFORMANCE_SUMMARY_PATH = PROCESSED_DIR / "backtest_performance_summary.csv"
BACKTEST_COST_IMPACT_SUMMARY_PATH = PROCESSED_DIR / "backtest_cost_impact_summary.csv"
BACKTEST_DAILY_RETURNS_PATH = PROCESSED_DIR / "backtest_daily_returns.parquet"
BACKTEST_PORTFOLIO_VALUES_PATH = PROCESSED_DIR / "backtest_portfolio_values.parquet"
BACKTEST_TRADING_DETAILS_PATH = PROCESSED_DIR / "backtest_trading_details.parquet"

# define the annual news coverage requirements
# year range: 2016 - 2021
# headline threshold for each ticker per year: 260 (approximately 5 headlines per week for 52 weeks)
NEWS_START_YEAR = 2016
NEWS_END_YEAR = 2021
NEWS_YEARS = list(range(NEWS_START_YEAR, NEWS_END_YEAR + 1))
NEWS_HEADLINE_THRESHOLD = 260

# define the batch size for processing headlines to limit memory usage
NEWS_BATCH_SIZE = 50_000

# define the columns for the headlines
HEADLINE_COLUMNS = ["Date", "Stock_symbol", "Article_title"]

# define the binary classification target
TARGET = "outperform_1d"