
import os
import sys
import joblib

from sklearn.model_selection import GridSearchCV, StratifiedKFold
# from sklearn.metrics import (
#     accuracy_score,
#     precision_score,
#     recall_score,
#     f1_score,
#     roc_auc_score
# )

from src.exception import CustomException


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
    Returns:
        report (dict): Performance metrics of each model.
    """
    try:
        report = {}
        trained_models = {}

        for name, model in models.items():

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

            best_model = gs.best_estimator_

            trained_models[name] = best_model

            report[name] = {
                "cv_f1": gs.best_score_,
                "best_params": gs.best_params_
            }

        return report, trained_models

    except Exception as e:
        raise CustomException(e, sys)
