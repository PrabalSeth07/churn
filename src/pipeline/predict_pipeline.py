import pandas as pd


class PredictPipeline:

    def __init__(self, pipeline):

        if pipeline is None:
            raise ValueError("Pipeline cannot be None.")

        self.pipeline = pipeline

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