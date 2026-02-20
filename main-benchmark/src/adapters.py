import h2o
import time
import numpy as np
import pandas as pd
from h2o.automl import H2OAutoML
from autogluon.tabular import TabularPredictor
from tpot import TPOTClassifier
from autosklearn.classification import AutoSklearnClassifier
from domain import AutoMLFramework


class AutoGluonWrapper(AutoMLFramework):
    def __init__(self):
        self.predictor = None

    def fit(self, X, y, time_limit=3600):
        train_data = pd.concat([X, y], axis=1)
        label = y.name
        self.predictor = TabularPredictor(
            label=label, eval_metric="balanced_accuracy"
        ).fit(
            train_data,
            time_limit=time_limit,
            presets="best_quality",
            num_stack_levels=2,
            num_gpus=1,
            verbosity=0,
        )

    def predict(self, X):
        return self.predictor.predict(X)

    def get_leaderboard(self):
        return self.predictor.leaderboard()


class H2OWrapper(AutoMLFramework):
    def __init__(self):
        h2o.init(nthreads=-1, max_mem_size="12G")
        self.model = None

    def fit(self, X, y, time_limit=3600):
        h2o_df = h2o.H2OFrame(pd.concat([X, y], axis=1))
        x_cols = list(X.columns)
        y_col = y.name
        h2o_df[y_col] = h2o_df[y_col].asfactor()

        self.model = H2OAutoML(
            max_runtime_secs=time_limit,
            seed=42,
            include_algos=["XGBoost", "GBM", "DRF"],
            preprocessing=["target_encoding"],
        )
        self.model.train(x=x_cols, y=y_col, training_frame=h2o_df)

    def predict(self, X):
        h2o_test = h2o.H2OFrame(X)
        preds = self.model.leader.predict(h2o_test).as_data_frame()
        return preds["predict"]

    def get_leaderboard(self):
        return self.model.leaderboard.as_data_frame()


class TPOTWrapper(AutoMLFramework):
    def __init__(self):
        self.model = TPOTClassifier(
            generations=100,
            population_size=100,
            scoring="balanced_accuracy",
            verbosity=2,
            random_state=42,
            n_jobs=-1,
            config_dict="TPOT cuML",  # Utiliza kernels GPU onde disponível
        )

    def fit(self, X, y, time_limit=3600):
        # TPOT não tem parâmetro de tempo fixo direto como fit(time),
        # então controlamos via gerações ou timeout interno se necessário.
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def get_leaderboard(self):
        return pd.DataFrame(self.model.pareto_front_fitted_pipelines_)


class AutoSklearnWrapper(AutoMLFramework):
    def __init__(self):
        self.model = AutoSklearnClassifier(
            time_left_for_this_task=3600, ensemble_size=50, n_jobs=-1, memory_limit=None
        )

    def fit(self, X, y, time_limit=3600):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def get_leaderboard(self):
        return pd.DataFrame(self.model.leaderboard())
