from __future__ import annotations

from pathlib import Path
from typing import Union

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


class ConcentrationRegressor:
    def __init__(self, regressor_type: str = "svr", **kwargs) -> None:
        self.regressor_type = regressor_type.lower()
        self.model = self._build_model(**kwargs)

    def _build_model(self, **kwargs) -> Pipeline:
        if self.regressor_type == "svr":
            svr_params = {
                "kernel": "rbf",
                "C": 200.0,
                "epsilon": 0.01,
                "gamma": "scale",
            }
            svr_params.update(kwargs)
            regressor = SVR(**svr_params)
        elif self.regressor_type == "ridge":
            ridge_params = {"alpha": 1.0}
            ridge_params.update(kwargs)
            regressor = Ridge(**ridge_params)
        else:
            raise ValueError(f"Unsupported regressor type: {self.regressor_type}")

        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", regressor),
            ]
        )

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        self.model.fit(X, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        prediction = self.model.predict(X)
        return np.asarray(prediction, dtype=np.float32)

    def save(self, model_path: Union[str, Path]) -> None:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "regressor_type": self.regressor_type,
                "model": self.model,
            },
            model_path,
        )

    @classmethod
    def load(cls, model_path: Union[str, Path]) -> "ConcentrationRegressor":
        checkpoint = joblib.load(model_path)
        instance = cls(regressor_type=checkpoint["regressor_type"])
        instance.model = checkpoint["model"]
        return instance
