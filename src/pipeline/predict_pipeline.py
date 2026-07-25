import pandas as pd


class PredictPipeline:

    def __init__(self, model, preprocessor):

        if model is None:
            raise ValueError("Model cannot be None.")

        if preprocessor is None:
            raise ValueError("Preprocessor cannot be None.")

        self.model = model
        self.preprocessor = preprocessor

    def predict(self, features: pd.DataFrame):

        transformed_features = self.preprocessor.transform(features)

        prediction = int(self.model.predict(transformed_features)[0])

        churn_probability = None
        stay_probability = None

        if hasattr(self.model, "predict_proba"):

            probabilities = self.model.predict_proba(transformed_features)[0]

            class_probability = {
                int(cls): float(prob)
                for cls, prob in zip(self.model.classes_, probabilities)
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