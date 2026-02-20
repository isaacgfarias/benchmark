import pandas as pd
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Dict, Any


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


class AutoMLFramework(ABC):
    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series, time_limit: int):
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.Series:
        pass

    @abstractmethod
    def get_leaderboard(self) -> pd.DataFrame:
        pass
