# Financial News Sentiment and Stock Returns
Evaluating whether incorporating financial news-based features, including headline sentiment and headline count, improves a classification-based stock selection strategy compared to using price-based features alone.

## Data sources

- Financial news: [FNSPID](https://huggingface.co/datasets/beachside1234/FNSPID)
- Historical stock prices and trading volume: Yahoo Finance, accessed using `yfinance`
- Headline sentiment classification: [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert)

## Setup and execution

This project was developed and tested using Python 3.12.16 on macOS.

On macOS, install the OpenMP runtime required by LightGBM if it is not already available:

```bash
brew install libomp
```

Create a virtual environment and install the required dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the complete pipeline from the project root:

```bash
python -m src.s1_download_data_and_build_stock_universe && \
python -m src.s2_clean_news_and_align_prices && \
python -m src.s3_build_return_labels_and_price_features && \
python -m src.s4_score_headlines_with_finbert && \
python -m src.s5_prepare_modeling_datasets && \
python -m src.s6_train_classification_models && \
python -m src.s7_portfolio_backtesting
```

Alternatively, execute notebooks 01-07 sequentially.

Raw and processed datasets are generated locally under `data/` and are excluded from version control.

The initial execution requires an internet connection to download the news dataset, historical prices, and pretrained FinBERT model.

## Rules for each stage

### 1. stock universe selection
- include only individual company stocks classified as `EQUITY` by Yahoo Finance
- require at least 260 distinct headlines per stock in each year from 2016 through 2021
- count each distinct headline once per stock and calendar date, ignoring differences in capitalization and whitespace (different headlines on the same day count separately)
- require at least one adjusted closing price during the download period, from January 2015 through January 2024

A total of 47 stocks were selected for the final stock universe, and all of them have complete adjusted closing prices for 2016-2023.

### 2. news and price data alignment
- use news and adjusted closing prices from 2016 through 2023
- assign each headline to the first trading day after its recorded UTC date (most headlines were timestamped at midnight UTC -> rarely tell whether they appeared before market close)
- count each distinct headline once per ticker and trading day, even if it appeared on multiple calendar dates assigned to that trading day
- keep stocks in the dataset on days when they have no headlines and record a headline count of zero
- use the same stocks and prediction dates for both models

To avoid partially observed news collection windows at the boundaries of the study period, prediction dates range from January 5, 2016 through December 15, 2023.

The aligned dataset covers 47 stocks across 2,002 trading days, for a total of 94,094 stock-day pairs.

### 3. return labels and price features
- compute each stock's next-trading-day return using the percentage change in adjusted closing price from day $t$ to day $t+1$ (store returns as decimals)
- use these returns to construct a binary classification target in stage 5
- make predictions using information available by the close of trading day $t$
- give both models the same five features, using only information available by the close of day $t$:
    - price: trailing returns over 1, 5, and 20 trading days
    - volume: today's trading volume divided by the average daily volume over the previous 20 trading days, excluding today
    - volatility: the sample standard deviation of the last 20 daily returns, including today's return
- use price history outside the prediction period to compute trailing features for the earliest dates and the next-day label for the final date

All 94,094 stock-day pairs have a next-trading-day return label and five price-based features with no missing or infinite values.

### 4. headline sentiment and daily stock sentiment
- use `ProsusAI/finbert` to estimate the probability of positive, negative, and neutral sentiment for each unique headline title
- compute each headline's sentiment score as the positive probability minus the negative probability, giving a value between -1 and +1
- assign the same score to every occurrence of an exact title across stocks and dates because FinBERT receives only the headline text
- give each headline equal weight when averaging sentiment scores for each stock and trading day, using the trading dates assigned in stage 2
- set `sentiment_mean` to zero on days without headlines and keep `headline_count` to distinguish those days from days when headline scores average to zero

FinBERT scored 212,345 unique titles across 274,466 headline rows. Of the 94,094 stock-day pairs, 77,556 had headlines and 16,538 had none.

### 5. classification target and modeling datasets
- compute the median next-trading-day return across all 47 stocks for each prediction date
- assign a binary classification target (`outperform_1d`) of 1 if a stock's next-trading-day return exceeds the median return, and 0 otherwise
- use five price-based features for the price-only model and add `sentiment_mean` and `headline_count` for the price + news model
- exclude realized future returns, median future returns, classification targets, and target end dates from the input features
- use expanding-window validation with three folds:
    - train on 2016-2018 and validate on 2019
    - train on 2016-2019 and validate on 2020
    - train on 2016-2020 and validate on 2021
- use 2016-2021 for final model training and reserve 2022-2023 for out-of-sample testing
- exclude observations whose target end dates extend beyond their assigned periods to prevent target leakage across split boundaries
- use identical training, validation, and test observations for both models

The classification dataset contains 94,094 stock-day pairs, with 51.07% belonging to class 0 and 48.93% belonging to class 1. The final training dataset contains 70,923 observations and the test dataset contains 23,124 observations, with 47 observations excluded at the train-test boundary.

### 6. classification model training and evaluation
- compare Logistic Regression and LightGBM using both price-only and price + news feature sets, resulting in four model configurations
- standardize input features for Logistic Regression using a pipeline fitted only on the corresponding training dataset
- use grid search with three expanding-window validation folds to select hyperparameters independently for each model configuration
- use identical hyperparameter search spaces for both feature sets within each algorithm
- use mean validation ROC-AUC as the primary metric for hyperparameter selection
- evaluate classification performance using ROC-AUC, accuracy, F1-score, and log loss, with a classification threshold of 0.5 for accuracy and F1-score
- retrain each model using its selected hyperparameters and the complete final training dataset from 2016-2021
- evaluate all four final models on the held-out test dataset from 2022-2023 without further hyperparameter tuning
- save and verify the complete tuning results, validation summary, test evaluation metrics, and predicted probabilities for subsequent backtesting

A total of 516 model fits were performed during hyperparameter tuning.

| Model | Mean validation ROC-AUC | Test ROC-AUC | Test accuracy | Test F1-score | Test log loss |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (price-only) | 0.5060 | 0.5020 | 0.5082 | 0.0511 | 0.6929 |
| Logistic Regression (price + news) | 0.5095 | 0.4967 | 0.5073 | 0.1071 | 0.6933 |
| LightGBM (price-only) | 0.5111 | 0.5044 | 0.5109 | 0.2688 | 0.6932 |
| LightGBM (price + news) | 0.5119 | 0.5017 | 0.5057 | 0.3367 | 0.6936 |

Adding news-based features slightly improved mean validation ROC-AUC for both algorithms, but these improvements did not generalize to the held-out test period. All four model configurations achieved test ROC-AUC scores close to 0.50, providing little evidence that incorporating news-based features improves out-of-sample predictive performance.

The verified test predictions cover 47 stocks across 492 trading days, resulting in 23,124 stock-day pairs for subsequent portfolio backtesting.

### 7. portfolio backtesting
- use the held-out predicted probabilities from stage 6 to evaluate four model-based stock selection strategies
- evaluate daily stock-ranking performance using ROC-AUC, Spearman rank correlation, and top-10 hit rate, defined as the proportion of selected stocks outperforming the daily median close-to-close return
- generate predictions using information available by the close of trading day $t$, execute portfolio rebalancing at the opening price of day $t+1$, and measure realized holding-period returns at the opening price of day $t+2$
- select the 10 stocks with the highest predicted probabilities on each prediction date and assign equal portfolio weights
- break prediction ties deterministically using stock symbols
- initialize each portfolio with $10,000
- apply a transaction cost of 0.1% per dollar traded, including both stock purchases and sales
- account for portfolio weight drift and the reduction in investable capital caused by transaction costs
- compare the four model-based strategies against an initially equal-weighted buy-and-hold benchmark consisting of all 47 stocks
- use 252 trading days per year for annualization and assume a zero risk-free rate when computing Sharpe ratios
- save and verify daily ranking results, portfolio performance metrics, transaction cost information, daily returns, and cumulative portfolio values

The backtesting period contains 492 daily holding periods, with the first execution date on January 4, 2022 and the final valuation date on December 19, 2023.

#### Daily ranking results

| Model | Mean daily ROC-AUC | Mean rank correlation | Mean top-10 hit rate |
|---|---:|---:|---:|
| Logistic Regression (price-only) | 0.5032 | 0.0071 | 48.31% |
| Logistic Regression (price + news) | 0.4947 | -0.0027 | 48.21% |
| LightGBM (price-only) | 0.5035 | 0.0118 | 49.76% |
| LightGBM (price + news) | 0.5003 | 0.0073 | 49.15% |

All four model configurations exhibited limited cross-sectional predictive ability. Incorporating news-based features reduced all three mean daily ranking metrics for both algorithms.

#### Portfolio performance results

| Strategy | Final portfolio value | Total return | Annualized return | Annualized volatility | Sharpe ratio | Maximum drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression (price-only) | $5,238.15 | -47.62% | -28.19% | 25.26% | -1.1842 | -53.82% |
| Logistic Regression (price + news) | $4,958.50 | -50.42% | -30.18% | 25.64% | -1.2726 | -54.65% |
| LightGBM (price-only) | $5,838.33 | -41.62% | -24.09% | 26.05% | -0.9277 | -52.74% |
| LightGBM (price + news) | $5,392.27 | -46.08% | -27.12% | 25.58% | -1.1086 | -53.94% |
| Buy-and-hold | $10,463.36 | 4.63% | 2.35% | 19.50% | 0.2164 | -20.62% |

#### Transaction cost impact

| Strategy | Gross total return | Net total return | Mean daily traded proportion | Total transaction cost |
|---|---:|---:|---:|---:|
| Logistic Regression (price-only) | 2.08% | -47.62% | 135.51% | $4,139.49 |
| Logistic Regression (price + news) | -3.36% | -50.42% | 135.53% | $4,321.95 |
| LightGBM (price-only) | 19.96% | -41.62% | 146.26% | $5,003.41 |
| LightGBM (price + news) | 8.39% | -46.08% | 141.81% | $4,820.36 |

The traded proportion includes both purchases and sales and can therefore exceed 100% of the pre-rebalancing portfolio value.

All four model-based strategies underperformed the buy-and-hold benchmark after accounting for transaction costs. Although LightGBM with price-only features achieved the highest gross total return among the model-based strategies (19.96%), substantial daily trading activity resulted in negative net returns.

Incorporating news-based features reduced both gross and net portfolio returns for both algorithms. Under the current backtesting configurations, the results provide little evidence that incorporating financial news improves portfolio performance.

Further robustness analysis is necessary to evaluate the sensitivity of these findings to alternative portfolio sizes and transaction cost assumptions.

#### Backtesting limitations

- The classification target is based on close-to-close returns, while portfolio performance is evaluated using open-to-open holding-period returns to simulate execution after prediction information becomes available.
- Transaction costs are modeled using a fixed proportional rate rather than empirically measured execution costs.
- The buy-and-hold benchmark differs from the model-based strategies in portfolio concentration and rebalancing frequency.
- Sharpe ratios assume a zero risk-free rate for simplicity.
- Final portfolio values are marked to market without additional liquidation costs.
- The retrospectively constructed stock universe may introduce survivorship and selection bias.
- The stock universe is selected using news coverage from 2016 through 2021, which includes information beyond the training cutoffs of the earlier expanding-window validation folds.
- The statistical significance of performance differences has not yet been evaluated.
- The price + news feature set includes both mean headline sentiment and headline count, so the individual contribution of sentiment cannot be isolated from the effect of news coverage.

## Reproducibility

The complete pipeline was executed successfully from scratch using both the Jupyter notebooks and Python scripts.

To verify consistency between the two implementations, all seven notebooks were executed sequentially, followed by scripts s2-s7 using the same downloaded input data. FinBERT inference and hyperparameter tuning were independently rerun during this verification.

All 17 regenerated output files matched the notebook-generated files exactly at full numerical precision and were byte-for-byte identical. The stock universe file also remained unchanged.

### Data reproducibility limitation

Historical adjusted prices obtained from Yahoo Finance may differ between independent downloads, even when the requested tickers and date ranges remain unchanged.

During fresh pipeline executions, differences in downloaded historical prices resulted in changes to price-based features, selected hyperparameters, and some model and backtesting results.

Therefore, exact numerical reproducibility depends on using the same input data snapshot and software environment. The results reported above are based on the verified data snapshot downloaded on January 1, 2027.