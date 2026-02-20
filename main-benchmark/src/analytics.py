import openml
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.impute import IterativeImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
import shap
import matplotlib.pyplot as plt


class XAIAnalyzer:
    @staticmethod
    def explain(model_wrapper, X_test, dataset_name):
        # Usa SHAP para explicabilidade global e local
        explainer = shap.Explainer(model_wrapper.predict, X_test)
        shap_values = explainer(X_test)

        # Global Summary Plot
        plt.figure()
        shap.summary_plot(shap_values, X_test, show=False)
        plt.savefig(f"shap_summary_{dataset_name}.png")

        # Local Waterfall (maior incerteza - simplificado para a primeira amostra)
        plt.figure()
        shap.plots.waterfall(shap_values[0])
        plt.savefig(f"shap_waterfall_{dataset_name}.png")
