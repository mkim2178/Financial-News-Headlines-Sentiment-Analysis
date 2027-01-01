import json
from time import perf_counter

import pandas as pd
import numpy as np

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    f1_score,
    log_loss
)

from lightgbm import LGBMClassifier

from src.constants import (
    CLASSIFICATION_DATA_PATH,
    VALIDATION_RESULTS_PATH,
    VALIDATION_SUMMARY_PATH,
    TEST_RESULTS_PATH,
    TEST_PREDICTIONS_PATH,
    TARGET
)

from src.s5_prepare_modeling_datasets import (
    FEATURE_SETS,
    build_validation_folds,
    build_final_split,
    verify_model_data,
    verify_splits
)

# set random seed for reproducibility
RANDOM_STATE = 42

# define the primary metric for hyperparameter tuning
PRIMARY_METRIC = "roc_auc"

# define the classification threshold
CLASSIFICATION_THRESHOLD = 0.5

# define the hyperparameter search spaces
PARAM_GRIDS = {
    "logistic_regression": {
        "classifier__alpha": [100.0, 10.0, 1.0, 0.1, 0.01] # access alpha through the pipeline step named "classifier"
    },
    "lightgbm": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "num_leaves": [7, 15, 31],
        "min_child_samples": [10, 20, 50]
    }
}


def load_classification_data() -> pd.DataFrame:
    """load and verify the classification dataset from s5"""

    # load the classification dataset
    model_data = pd.read_parquet(CLASSIFICATION_DATA_PATH)

    # verify that the dataset is not empty
    if model_data.empty:
        raise ValueError("classification dataset is empty")

    # verify the classification dataset
    verify_model_data(model_data)

    return model_data


def build_models() -> dict:
    """create the base classification models"""
    
    # define classification algorithms
    # logistic regression: standardize features and allow up to 1000 iterations for convergence
    # lightgbm: use a binary classification objective and suppress unnecessary logs
    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
        ]),
        "lightgbm": LGBMClassifier(
            objective="binary",
            random_state=RANDOM_STATE,
            verbosity=-1
        )
    }

    return models


def evaluate_predictions(
    y_true: pd.Series,
    y_prob: np.ndarray
) -> dict:
    """evaluate classification performance using predicted probabilities"""

    # convert predicted probabilities into binary predictions
    y_pred = (y_prob >= CLASSIFICATION_THRESHOLD).astype(int)

    # compute evaluation metrics
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0), # handle division by zero gracefully
        "log_loss": log_loss(y_true, y_prob)
    }


def tune_hyperparameters(
    base_model,
    param_grid: dict,
    features: list[str],
    folds: list[dict]
) -> pd.DataFrame:
    """perform hyperparameter tuning using expanding-window validation"""
    
    # store the results for all hyperparameter combinations
    results = []

    # iterate through all hyperparameter combinations
    for params in ParameterGrid(param_grid):

        # store evaluation metrics for each validation fold
        fold_metrics = []

        for fold in folds:
            train_data = fold["train"]
            val_data = fold["validation"]

            # extract training features and targets
            X_train = train_data[features]
            y_train = train_data[TARGET]

            # extract validation features and targets
            X_val = val_data[features]
            y_val = val_data[TARGET]

            # create a fresh model with the current hyperparameters
            # use clone to create a fresh and unfitted model with the same configuration as the base model (ensures independent training for each fold and hyperparameter combination)
            model = clone(base_model)
            model.set_params(**params)

            # train the model
            model.fit(X_train, y_train)

            # predict the probabilities of class 1
            y_prob = model.predict_proba(X_val)[:, 1]

            # evaluate validation performance
            metrics = evaluate_predictions(y_val, y_prob)
            fold_metrics.append(metrics)

        # summarize evaluation metrics across validation folds
        fold_results = pd.DataFrame(fold_metrics)

        result = {"params": params}

        for metric in fold_results.columns:
            result[f"mean_{metric}"] = fold_results[metric].mean() # measure average predictive performance
            result[f"std_{metric}"] = fold_results[metric].std() # measure how much performance varies across the three validation years

        results.append(result)
    
    # rank hyperparameter combinations by the primary evaluation metric
    tuning_results = (
        pd.DataFrame(results)
        .sort_values(f"mean_{PRIMARY_METRIC}", ascending=False)
        .reset_index(drop=True)
    )

    return tuning_results


def tune_all_models(
    models: dict,
    folds: list[dict]
) -> tuple[dict, dict]:
    """perform hyperparameter tuning for all model configurations"""

    # store the complete hyperparameter tuning results
    all_tuning_results = {}

    # store the best hyperparameters for each model configuration
    best_params = {}

    # iterate through the classification algorithms
    for model_name, base_model in models.items():

        # iterate through the feature sets
        for feature_name, features in FEATURE_SETS.items():

            # identify the model configuration
            config_name = f"{model_name}_{feature_name}"

            print(f"tuning {config_name}...", flush=True)

            # record the start time
            start_time = perf_counter()

            # perform hyperparameter tuning
            tuning_results = tune_hyperparameters(
                base_model=base_model,
                param_grid=PARAM_GRIDS[model_name],
                features=features,
                folds=folds
            )

            # store the complete tuning results
            all_tuning_results[config_name] = tuning_results

            # select the best hyperparameters
            best_params[config_name] = tuning_results.iloc[0]["params"]

            # compute the elapsed time
            elapsed_time = perf_counter() - start_time

            # report the best validation performance
            print(f"best parameters: {best_params[config_name]}")
            print(f"best mean ROC-AUC: {tuning_results.iloc[0]['mean_roc_auc']:.4f}")
            print(f"elapsed time: {elapsed_time:.2f} seconds")
            print()

    return all_tuning_results, best_params


def summarize_validation_results(
    all_tuning_results: dict
) -> pd.DataFrame:
    """summarize the best validation results for each model configuration"""

    # store the best validation results for each model configuration
    validation_summary = []

    # iterate through the complete tuning results
    for config_name, tuning_results in all_tuning_results.items():

        # extract the best-performing hyperparameter combination
        best_result = tuning_results.iloc[0].to_dict()

        # store the model configuration and corresponding results
        validation_summary.append({
            "model": config_name,
            **best_result # use double asterisk to unpack the dictionary into key-value pairs
        })

    # construct the validation summary DataFrame
    validation_summary = pd.DataFrame(validation_summary)

    return validation_summary


def train_final_models(
    models: dict,
    best_params: dict,
    final_train_data: pd.DataFrame
) -> dict:
    """train the final classification models using the selected hyperparameters"""

    # store the trained final models
    final_models = {}

    # iterate through the classification algorithms
    for model_name, base_model in models.items():

        # iterate through the feature sets
        for feature_name, features in FEATURE_SETS.items():

            # identify the model configuration
            config_name = f"{model_name}_{feature_name}"

            # extract the final training features and targets
            X_train = final_train_data[features]
            y_train = final_train_data[TARGET]

            # create a fresh model with the selected hyperparameters
            model = clone(base_model)
            model.set_params(**best_params[config_name])

            # train the final model
            model.fit(X_train, y_train)

            # store the trained model
            final_models[config_name] = model

            # report the training results
            print(f"trained {config_name}")
            print(f"training observations: {len(X_train):,}")
            print(f"features: {len(features)}")
            print()

    return final_models


def evaluate_final_models(
    models: dict,
    final_models: dict,
    test_data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """evaluate the final models on the held-out test dataset"""

    # store the evaluation results for each model configuration
    test_results = []

    # retain stock-day information for subsequent backtesting
    test_predictions = test_data[[
        "trading_date",
        "Stock_symbol",
        "target_end_date",
        "return_1d",
        TARGET
    ]].copy()

    # iterate through the classification algorithms
    for model_name in models:

        # iterate through the feature sets
        for feature_name, features in FEATURE_SETS.items():

            # identify the model configuration
            config_name = f"{model_name}_{feature_name}"

            # retrieve the trained final model
            model = final_models[config_name]

            # extract the test features and targets
            X_test = test_data[features]
            y_test = test_data[TARGET]

            # predict the probabilities of class 1
            y_prob = model.predict_proba(X_test)[:, 1]

            # evaluate held-out test performance
            metrics = evaluate_predictions(y_test, y_prob)

            # store the evaluation results
            test_results.append({
                "model": config_name,
                **metrics
            })

            # store predicted probabilities for backtesting
            test_predictions[config_name] = y_prob

    # construct the test results DataFrame
    test_results = pd.DataFrame(test_results)

    return test_results, test_predictions


def verify_test_predictions(
    test_predictions: pd.DataFrame,
    test_data: pd.DataFrame,
    final_models: dict
) -> None:
    """verify the completeness and validity of the test predictions"""

    # identify the predicted probability columns
    prediction_columns = list(final_models.keys())

    # verify that all test observations are retained
    if len(test_predictions) != len(test_data):
        raise ValueError("test prediction count does not match the test dataset")

    # verify that each stock-day pair appears only once
    if test_predictions.duplicated(
        subset=["trading_date", "Stock_symbol"]
    ).any():
        raise ValueError("duplicate stock-day pairs found")

    # verify that all expected prediction columns exist
    missing_columns = set(prediction_columns) - set(test_predictions.columns)

    if missing_columns:
        raise ValueError(f"missing prediction columns: {sorted(missing_columns)}")

    # verify that all predicted probabilities are finite
    if not np.isfinite(test_predictions[prediction_columns]).all().all():
        raise ValueError("missing or infinite predicted probabilities found")

    # verify that predicted probabilities are between 0 and 1
    if not (
        (test_predictions[prediction_columns] >= 0)
        & (test_predictions[prediction_columns] <= 1)
    ).all().all():
        raise ValueError("predicted probabilities outside the range [0, 1]")

    # verify that the original stock-day information remains unchanged
    metadata_columns = [
        "trading_date",
        "Stock_symbol",
        "target_end_date",
        "return_1d",
        TARGET
    ]

    pd.testing.assert_frame_equal(
        test_predictions[metadata_columns],
        test_data[metadata_columns],
        check_exact=True
    )


def save_modeling_results(
    all_tuning_results: dict,
    validation_summary: pd.DataFrame,
    test_results: pd.DataFrame,
    test_predictions: pd.DataFrame
) -> None:
    """save and verify the classification modeling results"""

    # combine the complete hyperparameter tuning results
    validation_results = pd.concat(
        [
            results.assign(model=config_name)
            for config_name, results in all_tuning_results.items()
        ],
        ignore_index=True
    )

    # convert hyperparameter dictionaries into JSON strings for storage
    # json.dumps provides a consistent storage format for hyperparameter dictionaries
    validation_results["params"] = validation_results["params"].apply(json.dumps)

    validation_summary_to_save = validation_summary.copy()
    validation_summary_to_save["params"] = validation_summary_to_save["params"].apply(json.dumps)

    # save the modeling results
    validation_results.to_parquet(VALIDATION_RESULTS_PATH, index=False)
    validation_summary_to_save.to_csv(VALIDATION_SUMMARY_PATH, index=False)
    test_results.to_csv(TEST_RESULTS_PATH, index=False)
    test_predictions.to_parquet(TEST_PREDICTIONS_PATH, index=False)

    # reload the saved modeling results
    saved_validation_results = pd.read_parquet(VALIDATION_RESULTS_PATH)
    saved_validation_summary = pd.read_csv(VALIDATION_SUMMARY_PATH)
    saved_test_results = pd.read_csv(TEST_RESULTS_PATH)
    saved_test_predictions = pd.read_parquet(TEST_PREDICTIONS_PATH)

    # verify the complete hyperparameter tuning results
    pd.testing.assert_frame_equal(
        saved_validation_results,
        validation_results.reset_index(drop=True),
        check_exact=True
    )

    # verify the validation summary
    pd.testing.assert_frame_equal(
        saved_validation_summary,
        validation_summary_to_save.reset_index(drop=True),
        check_exact=True
    )

    # verify the held-out test results
    pd.testing.assert_frame_equal(
        saved_test_results,
        test_results.reset_index(drop=True),
        check_exact=True
    )

    # verify the test predictions
    pd.testing.assert_frame_equal(
        saved_test_predictions,
        test_predictions.reset_index(drop=True),
        check_exact=True
    )

    # report the saved and verified modeling results
    print(f"saved {len(saved_validation_results):,} rows: {VALIDATION_RESULTS_PATH.name}")
    print(f"saved {len(saved_validation_summary):,} rows: {VALIDATION_SUMMARY_PATH.name}")
    print(f"saved {len(saved_test_results):,} rows: {TEST_RESULTS_PATH.name}")
    print(f"saved {len(saved_test_predictions):,} rows: {TEST_PREDICTIONS_PATH.name}")


def main():
    """train and evaluate the classification models"""

    # load and verify the classification dataset
    model_data = load_classification_data()

    print(f"stock-day pairs: {len(model_data):,}")
    print(f"stocks: {model_data['Stock_symbol'].nunique()}")
    print(f"trading days: {model_data['trading_date'].nunique():,}")
    print("classification dataset: verified")

    # construct the expanding-window validation folds
    folds = build_validation_folds(model_data)

    # construct the final training and held-out test datasets
    final_train_data, test_data = build_final_split(model_data)

    # verify the chronological boundaries
    verify_splits(folds, final_train_data, test_data)

    print(f"\nfinal training observations: {len(final_train_data):,}")
    print(f"test observations: {len(test_data):,}")
    print("chronological splits: verified")

    # construct the base classification models
    models = build_models()

    # perform hyperparameter tuning
    print("\nhyperparameter tuning")
    all_tuning_results, best_params = tune_all_models(models, folds)

    # summarize validation performance
    validation_summary = summarize_validation_results(all_tuning_results)

    print("\nvalidation results")
    print(validation_summary.round(4).to_string(index=False))

    # train the final classification models
    print("\nfinal model training")
    final_models = train_final_models(
        models,
        best_params,
        final_train_data
    )

    # evaluate held-out test performance
    test_results, test_predictions = evaluate_final_models(
        models,
        final_models,
        test_data
    )

    print("\nheld-out test results")
    print(test_results.round(4).to_string(index=False))

    # verify the test predictions
    verify_test_predictions(
        test_predictions,
        test_data,
        final_models
    )

    print("\ntest predictions: verified")

    # save and verify the modeling results
    save_modeling_results(
        all_tuning_results,
        validation_summary,
        test_results,
        test_predictions
    )


if __name__ == "__main__":
    main()