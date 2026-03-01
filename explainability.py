# ==============================================================
# 🔎 explainability.py (Updated for SHAP >= 0.42)
# ==============================================================

import shap
import numpy as np
    
def run_shap_explanation(model, X_df):
    explainer = shap.Explainer(model, X_df)
    shap_values = explainer(X_df, check_additivity=False)
    return shap_values

def plot_shap_summary(shap_values, X_df, class_index=1):
    """
    Handles both binary and multiclass safely.
    """

    # If shap_values is Explanation object (new API)
    if hasattr(shap_values, "values"):

        values = shap_values.values

        # Binary classification → values shape: (N, F)
        if len(values.shape) == 2:
            shap.summary_plot(values, X_df)

        # Multiclass → values shape: (N, F, C)
        elif len(values.shape) == 3:
            shap.summary_plot(values[:, :, class_index], X_df)

        else:
            raise ValueError("Unexpected SHAP value shape.")

    else:
        # Fallback for older SHAP versions
        shap.summary_plot(shap_values[class_index], X_df)