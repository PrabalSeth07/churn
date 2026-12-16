
import sys

import mlflow

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

from src.exception import CustomException
from src.logger import logging


class TrainPipeline:

    def run_pipeline(self):
        try:
            mlflow.set_tracking_uri("http://127.0.0.1:5000")
            mlflow.set_experiment("RetainXAI-Churn-Prediction")

            with mlflow.start_run(run_name="RetainXAI-Training"):

                logging.info("Training pipeline started.")

                # Step 1: Data Ingestion
                logging.info("Starting data ingestion.")

                data_ingestion = DataIngestion()

                train_data, test_data = (
                    data_ingestion.initiate_data_ingestion()
                )

                logging.info("Data ingestion completed.")

                # Step 2: Data Transformation
                logging.info("Starting data transformation.")

                data_transformation = DataTransformation()

                X_train, X_test, y_train, y_test = (
                    data_transformation.initiate_data_transformation(
                        train_data,
                        test_data
                    )
                )

                logging.info("Data transformation completed.")

                # Step 3: Model Training
                logging.info("Starting model training.")

                model_trainer = ModelTrainer()

                result = model_trainer.initiate_model_trainer(
                    X_train,
                    X_test,
                    y_train,
                    y_test
                )

                logging.info("Model training completed.")
                logging.info(
                f"Evaluation Results: {result}"
                )
                logging.info(
                    f"Best Model: {result['best_model']}"
                )

                return result

        except Exception as e:
            raise CustomException(e, sys)
if __name__ == "__main__":

    train_pipeline = TrainPipeline()

    result = train_pipeline.run_pipeline()

    print("\nBest Model:", result["best_model"])
    print(f"Accuracy : {result['accuracy']:.4f}")
    print(f"Precision: {result['precision']:.4f}")
    print(f"Recall   : {result['recall']:.4f}")
    print(f"F1 Score : {result['f1']:.4f}")
    print(f"ROC-AUC  : {result['roc_auc']:.4f}")