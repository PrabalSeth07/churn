import pandas as pd

from src.pipeline.explain_pipeline import ExplainPipeline
from src.logger import logging


class PredictPipeline:

    def __init__(self, pipeline):

        if pipeline is None:
            raise ValueError("Pipeline cannot be None.")

        self.pipeline = pipeline

        try:
            self.explain_pipeline = ExplainPipeline(pipeline)

            logging.info("SHAP explainer initialized successfully.")

        except Exception:
            self.explain_pipeline = None

            logging.exception("SHAP explainer initialization failed.")

    def predict(self, features: pd.DataFrame):

        prediction = int(self.pipeline.predict(features)[0])

        churn_probability = None
        stay_probability = None

        if hasattr(self.pipeline, "predict_proba"):

            probabilities = self.pipeline.predict_proba(features)[0]

            class_probability = {
                int(cls): float(prob)
                for cls, prob in zip(self.pipeline.classes_, probabilities)
            }

            churn_probability = round(
                class_probability.get(1, 0.0) * 100,
                2
            )

            stay_probability = round(
                class_probability.get(0, 0.0) * 100,
                2
            )

        return (
            prediction,
            churn_probability,
            stay_probability
        )

    def explain(self, features: pd.DataFrame, top_n=5):

        if self.explain_pipeline is None:
            return None

        try:
            return self.explain_pipeline.explain(
                features,
                top_n=top_n
            )

        except Exception:

            logging.exception("SHAP explanation failed.")

            return None