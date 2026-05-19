"""MLflow experiment helpers."""

import mlflow
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

MLFLOW_TRACKING_URI = str(Path(__file__).parent.parent / "mlruns")
EXPERIMENT_NAME = "search-ranking-lambdamart"


def setup_mlflow():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_run(
    run_name: str,
    params: Dict,
    metrics: Dict,
    per_type_metrics: Optional[Dict] = None,
    artifacts: Optional[List[str]] = None,
    model_path: Optional[str] = None,
    feature_list: Optional[List[str]] = None,
    n_train_queries: int = 0,
    n_train_docs: int = 0,
    n_labeled_pairs: int = 0,
):
    setup_mlflow()
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        if per_type_metrics:
            for qtype, type_metrics in per_type_metrics.items():
                for k, v in type_metrics.items():
                    mlflow.log_metric(f"{qtype}_{k}", v)

        mlflow.log_params({
            "n_train_queries": n_train_queries,
            "n_train_docs": n_train_docs,
            "n_labeled_pairs": n_labeled_pairs,
        })

        if feature_list:
            mlflow.log_param("n_features", len(feature_list))
            mlflow.log_text("\n".join(feature_list), "feature_list.txt")

        if artifacts:
            for path in artifacts:
                if Path(path).exists():
                    mlflow.log_artifact(path)

        if model_path and Path(model_path).exists():
            mlflow.log_artifact(model_path, artifact_path="model")
