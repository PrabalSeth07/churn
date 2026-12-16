import os
import sys

from src.components.data_transformation import DataTransformation

from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# from sklearn.svm import SVC

from xgboost import XGBClassifier

from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.exception import CustomException
from src.logger import logging

from src.utils import save_object
from src.utils import evaluate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join(
        "artifacts",
        "model.pkl"
    )


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, X_train, X_test, y_train, y_test):
        try:
            import mlflow
            logging.info("Received training and testing datasets.")

            RANDOM_STATE = 42

            negative_count = (y_train == 0).sum()
            positive_count = (y_train == 1).sum()

            if positive_count == 0 or negative_count == 0:
                raise ValueError("Training data must contain both target classes.")

            scale_pos_weight = float(negative_count / positive_count)

            logging.info(
                f"XGBoost scale_pos_weight: {scale_pos_weight:.4f}"
            )

            preprocessing_obj = DataTransformation().get_data_transformer_object()

            models = {
                "Logistic Regression": Pipeline([
                    ("preprocessor", preprocessing_obj),
                    ("classifier", LogisticRegression(
                        class_weight="balanced"
                    ))
                ]),

                "KNN": Pipeline([
                    ("preprocessor", preprocessing_obj),
                    ("classifier", KNeighborsClassifier())
                ]),

                "Decision Tree": Pipeline([
                    ("preprocessor", preprocessing_obj),
                    ("classifier", DecisionTreeClassifier(
                        random_state=RANDOM_STATE,
                        class_weight="balanced"
                    ))
                ]),

                "Random Forest": Pipeline([
                    ("preprocessor", preprocessing_obj),
                    ("classifier", RandomForestClassifier(
                        random_state=RANDOM_STATE,
                        class_weight="balanced"
                    ))
                ]),

                "AdaBoost": Pipeline([
                    ("preprocessor", preprocessing_obj),
                    ("classifier", AdaBoostClassifier(
                        random_state=RANDOM_STATE
                    ))
                ]),

                "Gradient Boosting": Pipeline([
                    ("preprocessor", preprocessing_obj),
                    ("classifier", GradientBoostingClassifier(
                        random_state=RANDOM_STATE
                    ))
                ]),

                "XGBoost": Pipeline([
                    ("preprocessor", preprocessing_obj),
                    ("classifier", XGBClassifier(
                        random_state=RANDOM_STATE,
                        eval_metric="logloss",
                        scale_pos_weight=scale_pos_weight
                    ))
                ]),

                "CatBoost": Pipeline([
                    ("preprocessor", preprocessing_obj),
                    ("classifier", CatBoostClassifier(
                        random_state=RANDOM_STATE,
                        verbose=False,
                        auto_class_weights="Balanced"
                    ))
                ])
            }

            params = {
                "Logistic Regression": {
                    "classifier__C": [0.01, 0.1, 1, 10],
                    "classifier__solver": ["liblinear", "lbfgs"]
                },

                "KNN": {
                    "classifier__n_neighbors": [3, 5, 7, 9],
                    "classifier__weights": ["uniform", "distance"]
                },

                # "SVC": {
                #     "classifier__C": [0.1, 1, 10],
                #     "classifier__kernel": ["linear", "rbf"]
                # },

                "Decision Tree": {
                    "classifier__criterion": ["gini", "entropy"],
                    "classifier__max_depth": [None, 10, 20],
                    "classifier__min_samples_split": [2, 5, 10]
                },

                "Random Forest": {
                    "classifier__n_estimators": [100, 200],
                    "classifier__criterion": ["gini", "entropy"],
                    "classifier__max_depth": [None, 10, 20]
                },

                "AdaBoost": {
                    "classifier__n_estimators": [50, 100],
                    "classifier__learning_rate": [0.01, 0.1, 1]
                },

                "Gradient Boosting": {
                    "classifier__n_estimators": [100, 200],
                    "classifier__learning_rate": [0.01, 0.1],
                    "classifier__max_depth": [3, 5]
                },

                "XGBoost": {
                    "classifier__n_estimators": [100, 200],
                    "classifier__learning_rate": [0.01, 0.1],
                    "classifier__max_depth": [3, 6]
                },

                # "XGBoost": {
                #     "classifier__n_estimators": [100, 200],
                #     "classifier__learning_rate": [0.05, 0.1],
                #     "classifier__max_depth": [3, 4, 6],
                #     "classifier__subsample": [0.8, 1.0],
                #     "classifier__colsample_bytree": [0.8, 1.0]
                # },

                "CatBoost": {
                    "classifier__iterations": [100, 200],
                    "classifier__learning_rate": [0.01, 0.1],
                    "classifier__depth": [4, 6]
                }
            }

            model_report, trained_models = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                models=models,
                param=params
            )

            best_model_name = max(
                model_report,
                key=lambda model: model_report[model]["cv_f1"]
            )

            best_model = trained_models[best_model_name]

            y_pred = best_model.predict(X_test)
            y_prob = best_model.predict_proba(X_test)[:, 1]

            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_prob)

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            logging.info("Best model pipeline saved successfully.")

            # MLflow tracking
            mlflow.log_param("best_model", best_model_name)

            mlflow.log_metrics({
                "best_cv_f1": model_report[best_model_name]["cv_f1"],
                "test_accuracy": accuracy,
                "test_precision": precision,
                "test_recall": recall,
                "test_f1": f1,
                "test_roc_auc": roc_auc
            })

            mlflow.log_artifact(
                self.model_trainer_config.trained_model_file_path,
                artifact_path="model"
            )

            logging.info("Final metrics and model artifact logged to MLflow.")

            logging.info(
                f"Accuracy: {accuracy:.4f},"
                f"Precision: {precision:.4f},"
                f"Recall: {recall:.4f},"
                f"F1: {f1:.4f},"
                f"ROC-AUC: {roc_auc:.4f}"
            )

            return {
                "best_model": best_model_name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "roc_auc": roc_auc
            }

        except Exception as e:
            raise CustomException(e, sys)