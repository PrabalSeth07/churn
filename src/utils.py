
import os
import sys
import joblib
import time

from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.exception import CustomException
from src.logger import logging


def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)

        joblib.dump(obj, file_path)

    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    try:
        return joblib.load(file_path)

    except Exception as e:
        raise CustomException(e, sys)


def evaluate_models(X_train, y_train, models, param):
    """
    Evaluate models using GridSearchCV and track
    experiments using MLflow.
    """
    try:
        import mlflow

        report = {}
        trained_models = {}

        for name, model in models.items():

            with mlflow.start_run(
                run_name=name,
                nested=True
            ):

                logging.info(f"Training started for {name}")
                start_time = time.perf_counter()

                cv_strategy = StratifiedKFold(
                    n_splits=5,
                    shuffle=True,
                    random_state=42
                )

                gs = GridSearchCV(
                    estimator=model,
                    param_grid=param[name],
                    cv=cv_strategy,
                    scoring="f1",
                    n_jobs=-1
                )

                gs.fit(X_train, y_train)

                training_duration = time.perf_counter() - start_time

                logging.info(
                    f"Training completed for {name} | "
                    f"CV F1: {gs.best_score_:.4f}"
                )

                logging.info(
                    f"Best parameters for {name}: {gs.best_params_}"
                )

                best_model = gs.best_estimator_

                trained_models[name] = best_model

                report[name] = {
                    "cv_f1": gs.best_score_,
                    "best_params": gs.best_params_
                }

                # MLflow parameter tracking
                mlflow.log_param("model_name", name)
                mlflow.log_param("cv_folds", 5)
                mlflow.log_param("scoring", "f1")
                mlflow.log_param("cv_random_state", 42)

                mlflow.log_params(gs.best_params_)

                # MLflow metric tracking
                mlflow.log_metric(
                    "cv_f1",
                    gs.best_score_
                )

                mlflow.log_metric(
                    "cv_f1_std",
                    gs.cv_results_["std_test_score"][
                        gs.best_index_
                    ]
                )

                mlflow.log_metric(
                    "hyperparameter_combinations",
                    len(gs.cv_results_["params"])
                )

                mlflow.log_metric(
                    "training_time_seconds",
                    training_duration
                )

        return report, trained_models

    except Exception as e:
        raise CustomException(e, sys)