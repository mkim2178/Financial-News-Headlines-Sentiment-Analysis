# Financial News Sentiment and Stock Returns
Evaluating whether incorporating financial news headline sentiment improves a classification-based stock selection strategy compared to using price-based features alone.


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

To ensure complete news coverage at both ends of the study period, prediction dates range from January 5, 2016 through December 15, 2023. The aligned dataset covers 47 stocks across 2,002 trading days, for a total of 94,094 stock-day pairs.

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