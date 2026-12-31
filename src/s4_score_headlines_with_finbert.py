from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path

import argparse
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.constants import (
    HEADLINES_PATH,
    MODEL_DATA_PATH,
    TITLE_SCORES_PATH,
    MODEL_DATA_WITH_SENTIMENT_PATH
)

MODEL_NAME = "ProsusAI/finbert"
BATCH_SIZE = 16
KEYS = ["trading_date", "Stock_symbol"]


def load_headlines() -> pd.DataFrame:
    """load cleaned headlines and their assigned trading dates from s2"""

    headlines = pd.read_parquet(HEADLINES_PATH)

    # verify if headlines are missing
    if headlines.empty:
        raise ValueError("no cleaned headlines found")

    # verify that each headline has text for FinBERT to score
    titles = headlines["Article_title"]
    if titles.isna().any() or titles.str.strip().eq("").any():
        raise ValueError("missing or blank headline titles found")

    return headlines


def load_finbert():
    """load FinBERT's tokenizer and sentiment classifier on the available device"""

    # use an NVIDIA GPU when available, then an Apple GPU, with CPU as the fallback
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    # load the tokenizer and pretrained sentiment classifier
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

    # move the classifier to the selected device and switch to evaluation mode
    model = model.to(device)
    model.eval()

    print(f"device: {next(model.parameters()).device}")
    print(f"sentiment labels: {model.config.id2label}")

    return tokenizer, model, device


def score_unique_titles(
    headlines: pd.DataFrame,
    tokenizer,
    model,
    device: torch.device
) -> pd.DataFrame:
    """score each unique headline once and return its sentiment probabilities, label, and score"""

    # remove duplicate headlines and give the titles consecutive row numbers
    unique_titles = headlines["Article_title"].drop_duplicates().reset_index(drop=True)

    # collect each batch's probabilities
    probability_batches = []

    # start the timer and process the headlines in batches
    start_time = perf_counter()

    # .inference_mode() lets pytorch skip tracking gradients during prediction
    with torch.inference_mode():
        # iterate over the unique headlines in batches of the specified batch size
        for start in range(0, len(unique_titles), BATCH_SIZE):

            # select up to BATCH_SIZE titles starting at position start, then convert them to a list
            batch = unique_titles.iloc[start: start + BATCH_SIZE].tolist()

            # tokenize the batch and move the inputs to FinBERT's device
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=model.config.max_position_embeddings,
                return_tensors="pt"
            ).to(device)

            # get three raw scores per headline, one for each sentiment class (positive, negative, neutral)
            logits = model(**inputs).logits
            
            # each row represents one headline, and each column represents a sentiment class
            # dim=1 applies softmax across the three classes so each row sums to 1
            probabilities = torch.softmax(logits, dim=1).cpu()
            
            # collect each batch on the CPU in the order the headlines were scored
            probability_batches.append(probabilities)

            # report the progress on every 10,000 headlines and after the final batch
            # count how many headlines have been processed so far, check whether the progress is an exact multiple of 10,000 or if it's the final batch
            # print out the time cost in minutes for the processed headlines
            completed = start + len(batch)
            if completed % 10000 == 0 or completed == len(unique_titles):
                elapsed = perf_counter() - start_time
                print(f"scored {completed:,}/{len(unique_titles):,} titles in {elapsed / 60:.1f} minutes")

    # get the sentiment labels in the same order as FinBERT's output columns
    # model.config.id2label looks up the sentiment name for each output column (positive, negative, neutral)
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

    # stack the batches vertically in scoring order so each title lines up with its probabilities
    title_scores = pd.DataFrame(torch.cat(probability_batches, dim=0).numpy(), columns=labels)
    title_scores.insert(0, "Article_title", unique_titles)

    # assign each headline the sentiment label with the highest probability
    # .idxmax returns the column label with the highest value for each row
    title_scores["sentiment_label"] = title_scores[labels].idxmax(axis=1)

    # compute the sentiment score by subtracting the negative probability from the positive probability
    title_scores["sentiment_score"] = title_scores["positive"] - title_scores["negative"]

    return title_scores


def verify_title_scores(
    headlines: pd.DataFrame,
    title_scores: pd.DataFrame
) -> None:
    """verify title coverage, sentiment probabilities, labels, and scores"""

    # check that each title appears once in the score table
    titles = title_scores["Article_title"]
    if titles.isna().any() or not titles.is_unique:
        raise ValueError("missing or duplicate titles found in the sentiment scores")

    # verify that every headline from s2 has a matching title score
    missing = ~headlines["Article_title"].isin(titles)
    if missing.any():
        missing_count = headlines.loc[missing, "Article_title"].nunique()
        raise ValueError(f"missing sentiment scores for {missing_count:,} unique titles")

    # verify that all three probabilities are present and between 0 and 1
    probs = title_scores[["positive", "negative", "neutral"]]
    if probs.isna().any().any() or not (probs.ge(0) & probs.le(1)).all().all():
        raise ValueError("missing sentiment probabilities or values outside [0, 1]")

    # allow for small rounding differences when summing each row's probabilities
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("sentiment probabilities must sum to 1 for each title")

    # reject missing predictions before comparing labels and scores with their expected values
    if title_scores[["sentiment_label", "sentiment_score"]].isna().any().any():
        raise ValueError("missing sentiment labels or scores found")

    # verify that each label matches the sentiment class with the highest probability
    expected_labels = probs.idxmax(axis=1)
    if not title_scores["sentiment_label"].eq(expected_labels).all():
        raise ValueError("sentiment labels do not match the highest probabilities")

    # verify that each score equals the positive probability minus the negative probability
    expected_scores = probs["positive"] - probs["negative"]
    if not title_scores["sentiment_score"].eq(expected_scores).all():
        raise ValueError("sentiment scores do not match the saved probabilities")


def save_title_scores(
    headlines: pd.DataFrame,
    title_scores: pd.DataFrame
) -> None:
    """verify and save one row of FinBERT results per unique title"""

    # check title coverage, probabilities, labels, and scores before saving
    verify_title_scores(headlines, title_scores)

    # write to a temporary file in the same directory as the final output
    with TemporaryDirectory(dir=TITLE_SCORES_PATH.parent) as temp_dir:
        temp_path = Path(temp_dir) / TITLE_SCORES_PATH.name
        title_scores.to_parquet(temp_path, index=False)

        # verify that the saved table matches the in-memory results exactly
        saved_scores = pd.read_parquet(temp_path)
        pd.testing.assert_frame_equal(saved_scores, title_scores, check_exact=True)

        # replace the previous file only after verification succeeds
        temp_path.replace(TITLE_SCORES_PATH)


def load_title_scores(headlines: pd.DataFrame) -> pd.DataFrame:
    """load saved FinBERT scores and verify that they cover the current headlines"""

    title_scores = pd.read_parquet(TITLE_SCORES_PATH)
    
    # check title coverage, probabilities, labels, and scores before reusing them
    verify_title_scores(headlines, title_scores)

    return title_scores


def combine_headlines_and_scores(
    headlines: pd.DataFrame,
    title_scores: pd.DataFrame
) -> pd.DataFrame:
    """match each cleaned headline row to its title's FinBERT results"""

    # merge headlines and sentiment scores on the Article_title column
    # use left join so that all headlines are retained even if their title's sentiment score is missing
    # validate many-to-one relationship to ensure each title has at most one corresponding sentiment score
    scored_headlines = headlines.merge(
        title_scores,
        on="Article_title",
        how="left",
        validate="many_to_one"
    )

    # verify that the join preserved every headline row and matched it to a score
    if len(scored_headlines) != len(headlines):
        raise ValueError("headline row count changed after joining sentiment scores")

    if scored_headlines["sentiment_score"].isna().any():
        raise ValueError("some headlines are missing sentiment scores after the join")

    return scored_headlines


def compute_daily_sentiment(scored_headlines: pd.DataFrame) -> pd.DataFrame:
    """compute the mean sentiment score and headline count for each stock-day pair"""

    # group headlines by trading date and stock symbol
    # give each headline equal weight when computing the daily mean
    daily_sentiment = (
        scored_headlines.groupby(KEYS, as_index=False)
        .agg(
            sentiment_mean=("sentiment_score", "mean"),
            scored_headline_count=("sentiment_score", "size")
        )
    )

    # verify that every scored headline contributed to a stock-day group
    if daily_sentiment["scored_headline_count"].sum() != len(scored_headlines):
        raise ValueError("some scored headlines are missing from the stock-day groups")

    return daily_sentiment


def join_daily_sentiment(
    model_data: pd.DataFrame,
    daily_sentiment: pd.DataFrame
) -> pd.DataFrame:
    """add daily sentiment to s3's model data and assign zero to stock-days without headlines"""

    # keep every s3 stock-day pair and verify that both tables have unique join keys
    model_data_with_sentiment = model_data.merge(
        daily_sentiment,
        on=KEYS,
        how="left",
        validate="one_to_one"
    )

    # verify that every daily sentiment group matched a stock-day pair in s3
    matched_groups = model_data_with_sentiment["scored_headline_count"].notna().sum()
    if matched_groups != len(daily_sentiment):
        raise ValueError("some daily sentiment groups have no matching stock-day pair in s3")

    # compare the number of scored headlines with s3's original headline count
    no_news = model_data_with_sentiment["headline_count"].eq(0)
    scored_counts = model_data_with_sentiment["scored_headline_count"].fillna(0)

    if not scored_counts.eq(model_data_with_sentiment["headline_count"]).all():
        raise ValueError("scored headline counts do not match s3's headline counts")

    # verify that sentiment is missing exactly on stock-days without headlines
    if not model_data_with_sentiment["sentiment_mean"].isna().eq(no_news).all():
        raise ValueError("missing daily sentiment does not match the stock-days without headlines")

    # assign zero sentiment to stock-days without headlines and keep s3's original count
    model_data_with_sentiment.loc[no_news, "sentiment_mean"] = 0.0
    model_data_with_sentiment = model_data_with_sentiment.drop(columns="scored_headline_count")

    return model_data_with_sentiment


def verify_model_data_with_sentiment(
    model_data: pd.DataFrame,
    model_data_with_sentiment: pd.DataFrame
) -> None:
    """verify that the join preserved s3's data and added valid daily sentiment scores"""

    # check that each stock-day pair appears only once
    if model_data_with_sentiment.duplicated(subset=KEYS).any():
        raise ValueError("duplicate stock-day pairs found after joining daily sentiment")

    # verify that all original s3 rows, columns, and values are unchanged
    pd.testing.assert_frame_equal(
        model_data_with_sentiment[model_data.columns],
        model_data,
        check_exact=True
    )

    # verify that every daily sentiment score is present and between -1 and 1
    sentiment = model_data_with_sentiment["sentiment_mean"]
    if sentiment.isna().any() or not sentiment.between(-1, 1).all():
        raise ValueError("missing daily sentiment scores or values outside [-1, 1]")

    # verify that stock-days without headlines have a sentiment score of zero
    no_news = model_data_with_sentiment["headline_count"].eq(0)
    if not sentiment.loc[no_news].eq(0).all():
        raise ValueError("stock-days without headlines must have zero sentiment")


def save_model_data_with_sentiment(
    model_data: pd.DataFrame,
    model_data_with_sentiment: pd.DataFrame
) -> None:
    """verify and save the model data with daily sentiment scores"""

    # verify that the join preserved s3's data and added valid daily sentiment scores
    verify_model_data_with_sentiment(model_data, model_data_with_sentiment)

    # write to a temporary subfolder alongside the final output
    with TemporaryDirectory(dir=MODEL_DATA_WITH_SENTIMENT_PATH.parent) as temp_dir:
        temp_path = Path(temp_dir) / MODEL_DATA_WITH_SENTIMENT_PATH.name
        model_data_with_sentiment.to_parquet(temp_path, index=False)

        # verify that the saved table matches the in-memory results exactly
        saved_data = pd.read_parquet(temp_path)
        pd.testing.assert_frame_equal(
            saved_data,
            model_data_with_sentiment,
            check_exact=True
        )

        # replace the previous file only after verification succeeds
        temp_path.replace(MODEL_DATA_WITH_SENTIMENT_PATH)


def main():
    """score financial headlines and add daily sentiment to s3's model data"""

    # allow a fresh FinBERT run even when saved title scores are available
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="rerun FinBERT on all unique titles and replace the saved scores"
    )
    args = parser.parse_args()

    # load the cleaned headlines and their assigned trading dates from s2
    headlines = load_headlines()
    print(f"headline rows: {len(headlines):,}")
    print(f"unique titles: {headlines['Article_title'].nunique():,}")

    # reuse verified scores unless the file is missing or the user requests a fresh run
    if TITLE_SCORES_PATH.is_file() and not args.rescore:
        title_scores = load_title_scores(headlines)
        print(f"loaded and verified {len(title_scores):,} unique title scores")
    else:
        tokenizer, model, device = load_finbert()
        title_scores = score_unique_titles(headlines, tokenizer, model, device)
        save_title_scores(headlines, title_scores)
        print(f"saved and verified {len(title_scores):,} unique titles in {TITLE_SCORES_PATH.name}")

    # match the scores to the original headlines and average them by stock and trading date
    scored_headlines = combine_headlines_and_scores(headlines, title_scores)
    daily_sentiment = compute_daily_sentiment(scored_headlines)
    print(f"stock-day pairs with headlines: {len(daily_sentiment):,}")

    # join daily sentiment to s3, including stock-days without headlines
    model_data = pd.read_parquet(MODEL_DATA_PATH)
    model_data_with_sentiment = join_daily_sentiment(model_data, daily_sentiment)
    no_news = model_data_with_sentiment["headline_count"].eq(0)
    print(f"stock-day pairs without headlines: {no_news.sum():,}")

    # verify and save the combined model data
    save_model_data_with_sentiment(model_data, model_data_with_sentiment)
    print(f"saved and verified {len(model_data_with_sentiment):,} rows in {MODEL_DATA_WITH_SENTIMENT_PATH.name}")


if __name__ == "__main__":
    main()