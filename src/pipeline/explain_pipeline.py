import numpy as np
import pandas as pd
import shap

from scipy.sparse import issparse


class ExplainPipeline:

    def __init__(self, pipeline):

        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.classifier = pipeline.named_steps["classifier"]

        self.explainer = shap.TreeExplainer(
            self.classifier,
            model_output="raw"
        )

        self.feature_names = (
            self.preprocessor.get_feature_names_out()
        )

    def explain(self, features: pd.DataFrame, top_n=5):

        if len(features) != 1:
            raise ValueError("Expected exactly one customer.")

        transformed_features = self.preprocessor.transform(
            features
        )

        if issparse(transformed_features):
            transformed_features = transformed_features.toarray()

        shap_values = self.explainer.shap_values(
            transformed_features
        )

        shap_values = np.asarray(shap_values)

        if shap_values.shape != (1, len(self.feature_names)):
            raise ValueError("Unexpected SHAP output shape.")

        shap_values = shap_values[0]

        feature_contributions = {}

        for feature_name, shap_value in zip(
            self.feature_names, shap_values
        ):

            original_feature = feature_name.split("__", 1)[1]
            original_feature = original_feature.split("_", 1)[0]

            feature_contributions[original_feature] = (
                feature_contributions.get(original_feature, 0.0)
                + float(shap_value)
            )

        explanations = []

        for feature, contribution in feature_contributions.items():

            explanations.append({
                "feature": feature,
                "value": str(features.iloc[0][feature]),
                "contribution": contribution,
                "impact": (
                    "increases_churn" if contribution > 0
                    else "decreases_churn" if contribution < 0
                    else "neutral"
                )
            })

        explanations.sort(
            key=lambda item: abs(item["contribution"]),
            reverse=True
        )

        base_value = float(
            np.asarray(self.explainer.expected_value).item()
        )

        return {
            "base_value": base_value,
            "total_contribution": float(np.sum(shap_values)),
            "explanations": explanations[:top_n]
        }