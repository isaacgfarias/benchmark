import os
import ray

# Force the runtime environment to include setuptools
runtime_env = {"pip": ["setuptools", "wheel"]}

# Initialize ray with this environment before AutoGluon does it
if not ray.is_initialized():
    ray.init(runtime_env=runtime_env, ignore_reinit_error=True)

import time
import pickle
import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import h2o
import openml
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
from typing import List
from h2o.automl import H2OAutoML
from autogluon.tabular import TabularPredictor
from tpot import TPOTClassifier
from sklearn.experimental import enable_iterative_imputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.impute import IterativeImputer
from imblearn.over_sampling import SMOTE
from scikit_posthocs import posthoc_nemenyi_friedman
import scipy.stats as stats

try:
    import setuptools
    import pkg_resources
except ImportError as e:
    print(f"\nERROR DE IMPORTACAO: {e}\n")

# ==========================================
# 1. ENTIDADES
# ==========================================


@dataclass
class BenchmarkResult:
    framework: str
    dataset: str
    round_idx: int
    accuracy: float
    balanced_accuracy: float
    f1_weighted: float
    mcc: float
    auc_roc: float
    training_time: float
    inference_time_ms_per_row: float


class AutoMLWrapper(ABC):
    @abstractmethod
    def train(self, X: pd.DataFrame, y: pd.Series):
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame):
        pass


# ==========================================
# 2. ADAPTADORES (WRAPPERS)
# ==========================================


class AutoGluonWrapper(AutoMLWrapper):
    def train(self, X, y):
        data = pd.concat([X, y], axis=1)
        self.predictor = TabularPredictor(label=y.name, eval_metric="roc_auc").fit(
            data, presets="best_quality", num_gpus=1, num_stack_levels=2, verbosity=0
        )

    def predict(self, X):
        return self.predictor.predict(X), self.predictor.predict_proba(X)


class H2OAutoMLWrapper(AutoMLWrapper):
    def __init__(self):
        h2o.init(nthreads=-1, max_mem_size="8G")

    def train(self, X, y):
        train_hf = h2o.H2OFrame(pd.concat([X, y], axis=1))
        train_hf[y.name] = train_hf[y.name].asfactor()
        self.aml = H2OAutoML(max_runtime_secs=3600, seed=42, include_algos=["XGBoost"])
        self.aml.train(y=y.name, training_frame=train_hf)

    def predict(self, X):
        test_hf = h2o.H2OFrame(X)
        preds = self.aml.leader.predict(test_hf).as_data_frame()
        return preds["predict"], preds.drop("predict", axis=1)


class TPOTWrapper(AutoMLWrapper):
    def train(self, X, y):
        self.model = TPOTClassifier(
            generations=100, population_size=100, n_jobs=-1, random_state=42
        )
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X), self.model.predict_proba(X)


class AutoSklearnWrapper(AutoMLWrapper):
    """Wrapper isolado que executa no ambiente .venv_legacy"""

    def __init__(self, python_path="legacy_benchmark/.venv/bin/python3.10"):
        self.python_path = python_path

    def train(self, X, y):
        X.to_pickle("tmp_X.pkl")
        y.to_pickle("tmp_y.pkl")
        code = """
import pickle
import pandas as pd
from autosklearn.classification import AutoSklearnClassifier
X, y = pd.read_pickle('tmp_X.pkl'), pd.read_pickle('tmp_y.pkl')
model = AutoSklearnClassifier(time_left_for_this_task=3600, ensemble_size=50, n_jobs=-1)
model.fit(X, y)
with open('askl_model.pkl', 'wb') as f: pickle.dump(model, f)
"""

        subprocess.run([self.python_path, "-c", code], check=True)

    def predict(self, X):
        X.to_pickle("tmp_X_test.pkl")
        code = """
import pickle
import pandas as pd
with open('askl_model.pkl', 'rb') as f: model = pickle.load(f)
X = pd.read_pickle('tmp_X_test.pkl')
p, pb = model.predict(X), model.predict_proba(X)
with open('tmp_out.pkl', 'wb') as f: pickle.dump((p, pb), f)
"""

        subprocess.run([self.python_path, "-c", code], check=True)
        return pickle.load(open("tmp_out.pkl", "rb"))


# ==========================================
# 3. PIPELINE DE EXPERIMENTO (USE CASE)
# ==========================================


class HealthBenchmarkOrchestrator:
    def __init__(self):
        self.dataset_ids = [37, 1510, 1464, 1466, 2073]
        self.seeds = [
            2,
            3,
            5,
            7,
            11,
            13,
            17,
            19,
            23,
            29,
            31,
            37,
            41,
            43,
            47,
            53,
            59,
            61,
            67,
            71,
        ]
        self.results: List[BenchmarkResult] = []
        os.makedirs("./results", exist_ok=True)

    def run(self):
        for ds_id in self.dataset_ids:
            ds = openml.datasets.get_dataset(ds_id)
            X, y, _, _ = ds.get_data(target=ds.default_target_attribute)

            # if not np.issubdtype(y.dtype, np.number):
            if not pd.api.types.is_numeric_dtype(y):
                y = pd.Series(pd.factorize(y)[0], name=y.name)

            for idx, seed in enumerate(self.seeds):
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, stratify=y, random_state=seed
                )

                # Preprocessamento Clínico
                imputer = IterativeImputer(random_state=seed)
                X_train = pd.DataFrame(
                    imputer.fit_transform(X_train), columns=X_train.columns
                )
                X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)
                X_train, y_train = SMOTE(random_state=seed).fit_resample(
                    X_train, y_train
                )

                wrappers = {
                    "AutoGluon": AutoGluonWrapper(),
                    "H2O": H2OAutoMLWrapper(),
                    "TPOT": TPOTWrapper(),
                    "AutoSklearn": AutoSklearnWrapper(),
                }

                for name, wrapper in wrappers.items():
                    # Treino
                    start_t = time.time()
                    wrapper.train(X_train, y_train)
                    train_time = time.time() - start_t

                    # Inferência e Latência
                    start_i = time.time()
                    y_pred, y_prob = wrapper.predict(X_test)
                    inf_time = ((time.time() - start_i) * 1000) / len(X_test)

                    # Métricas
                    self.results.append(
                        BenchmarkResult(
                            framework=name,
                            dataset=ds.name,
                            round_idx=idx,
                            accuracy=accuracy_score(y_test, y_pred),
                            balanced_accuracy=balanced_accuracy_score(y_test, y_pred),
                            f1_weighted=f1_score(y_test, y_pred, average="weighted"),
                            mcc=matthews_corrcoef(y_test, y_pred),
                            auc_roc=roc_auc_score(
                                y_test,
                                y_prob.iloc[:, 1]
                                if hasattr(y_prob, "iloc")
                                else y_prob[:, 1],
                                multi_class="ovr",
                            ),
                            training_time=train_time,
                            inference_time_ms_per_row=inf_time,
                        )
                    )
                    if name == "H2O":
                        h2o.cluster().shutdown()

        self.finalize()

    def finalize(self):
        df = pd.DataFrame([asdict(r) for r in self.results])
        df.to_csv("final_results.csv", index=False)

        # Estatística: Friedman + Nemenyi
        pivot = df.pivot_table(
            index=["dataset", "round_idx"], columns="framework", values="auc_roc"
        )
        _, p = stats.friedmanchisquare(*[pivot[c] for c in pivot.columns])
        if p < 0.05:
            posthoc = posthoc_nemenyi_friedman(pivot)
            posthoc.to_csv("./results/nemenyi_matrix.csv")


if __name__ == "__main__":
    HealthBenchmarkOrchestrator().run()
