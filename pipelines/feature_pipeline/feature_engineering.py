import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from pipelines.orchestrator.pipeline_orchestrator import PipelineContext

logger = logging.getLogger(__name__)


class TimeWindowAggregator:
    def __init__(self, window: str, aggregations: List[str]):
        self.window = window
        self.aggregations = aggregations
        self.window_seconds = self._parse_window(window)

    def _parse_window(self, window: str) -> int:
        unit = window[-1]
        value = int(window[:-1])
        multipliers = {"h": 3600, "d": 86400, "w": 604800}
        return value * multipliers.get(unit, 86400)

    def fit_transform(self, df: pd.DataFrame, group_col: str, value_col: str) -> pd.DataFrame:
        if "timestamp" not in df.columns:
            return pd.DataFrame()

        now = df["timestamp"].max()
        cutoff = now - pd.Timedelta(seconds=self.window_seconds)
        window_df = df[df["timestamp"] >= cutoff]

        agg_dict = {}
        for agg in self.aggregations:
            if agg == "count":
                agg_dict[f"{value_col}_{self.window}_count"] = (value_col, "count")
            elif agg == "sum":
                agg_dict[f"{value_col}_{self.window}_sum"] = (value_col, "sum")
            elif agg == "mean":
                agg_dict[f"{value_col}_{self.window}_mean"] = (value_col, "mean")
            elif agg == "std":
                agg_dict[f"{value_col}_{self.window}_std"] = (value_col, "std")
            elif agg == "max":
                agg_dict[f"{value_col}_{self.window}_max"] = (value_col, "max")
            elif agg == "min":
                agg_dict[f"{value_col}_{self.window}_min"] = (value_col, "min")

        if not agg_dict:
            return pd.DataFrame()

        result = window_df.groupby(group_col).agg(**{
            k: (v[0], v[1]) for k, v in agg_dict.items()
        }).reset_index()

        return result


class OnlineFeatureStore:
    def __init__(self, redis_host: str = "localhost", redis_port: int = 6379):
        self.redis_host = redis_host
        self.redis_port = redis_port
        self._client = None

    @property
    def client(self):
        if self._client is None:
            import redis
            self._client = redis.Redis(
                host=self.redis_host,
                port=self.redis_port,
                decode_responses=True,
            )
        return self._client

    def get_feature(self, entity_key: str, feature_name: str) -> Optional[str]:
        return self.client.hget(f"features:{entity_key}", feature_name)

    def set_feature(self, entity_key: str, feature_name: str, value: str, ttl: int = 3600):
        self.client.hset(f"features:{entity_key}", feature_name, value)
        self.client.expire(f"features:{entity_key}", ttl)

    def get_entity_features(self, entity_key: str) -> Dict[str, str]:
        return self.client.hgetall(f"features:{entity_key}")

    def set_entity_features(self, entity_key: str, features: dict, ttl: int = 3600):
        self.client.hset(f"features:{entity_key}", mapping=features)
        self.client.expire(f"features:{entity_key}", ttl)

    def bulk_get(self, entity_keys: List[str]) -> Dict[str, dict]:
        pipe = self.client.pipeline()
        for key in entity_keys:
            pipe.hgetall(f"features:{key}")
        results = pipe.execute()
        return {k: v for k, v in zip(entity_keys, results) if v}


class OfflineFeatureStore:
    def __init__(self, base_path: str = "s3://feature-store/"):
        self.base_path = base_path

    def save_feature_group(self, name: str, df: pd.DataFrame):
        path = f"{self.base_path}/{name}/dt={datetime.now().strftime('%Y-%m-%d')}"
        df.to_parquet(path)
        logger.info(f"Saved feature group '{name}' ({len(df)} rows) to {path}")

    def load_feature_group(self, name: str, date: Optional[str] = None) -> pd.DataFrame:
        date = date or datetime.now().strftime("%Y-%m-%d")
        path = f"{self.base_path}/{name}/dt={date}"
        return pd.read_parquet(path)


class FeaturePipeline:
    def __init__(self, config: dict):
        self.config = config
        self.pipeline_config = config["pipelines"]["feature"]
        self.offline_store = OfflineFeatureStore()
        self.online_store = OnlineFeatureStore()
        self.aggregators: List[TimeWindowAggregator] = []

        for fg_name, fg_config in self.pipeline_config["feature_groups"].items():
            for window in fg_config.get("window", []):
                self.aggregators.append(
                    TimeWindowAggregator(
                        window=window,
                        aggregations=fg_config.get("aggregations", ["count"]),
                    )
                )

    def __call__(self, context: PipelineContext) -> dict:
        run = context.run
        logger.info(f"Feature pipeline started: {run.run_id}")

        data_artifact = context.artifact_store.load_artifact(
            run.run_id.replace("feature_pipeline", "data_pipeline"),
            "data_path",
        ) if False else self._load_latest_data()

        features = self._build_features(data_artifact)

        for fg_name, fg_df in features.items():
            self.offline_store.save_feature_group(fg_name, fg_df)

        return {
            "metrics": {
                "feature_groups": len(features),
                "total_features": sum(len(fg.columns) for fg in features.values()),
            },
            "artifacts": {
                "feature_groups": list(features.keys()),
            },
        }

    def _load_latest_data(self) -> pd.DataFrame:
        return pd.DataFrame()

    def _build_features(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        feature_groups = {}

        user_features = self._compute_user_features(df)
        if not user_features.empty:
            feature_groups["user_features"] = user_features

        ad_features = self._compute_ad_features(df)
        if not ad_features.empty:
            feature_groups["ad_features"] = ad_features

        context_features = self._compute_context_features(df)
        if not context_features.empty:
            feature_groups["context_features"] = context_features

        return feature_groups

    def _compute_user_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "user_id" not in df.columns:
            return pd.DataFrame()

        user_dfs = []
        for agg in self.aggregators:
            result = agg.fit_transform(df, "user_id", "click")
            if not result.empty:
                user_dfs.append(result)

        if not user_dfs:
            return pd.DataFrame()

        result = user_dfs[0]
        for udf in user_dfs[1:]:
            result = result.merge(udf, on="user_id", how="outer")

        result = result.fillna(0)
        return result

    def _compute_ad_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "ad_id" not in df.columns:
            return pd.DataFrame()

        ad_stats = df.groupby("ad_id").agg(
            ad_impressions=("user_id", "count"),
            ad_clicks=("click", "sum"),
            ad_ctr=("click", "mean"),
            ad_avg_bid=("ad_bid_price", "mean"),
        ).reset_index()
        ad_stats["ad_ctr"] = ad_stats["ad_ctr"].fillna(0)
        return ad_stats

    def _compute_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "hour_of_day" not in df.columns:
            return pd.DataFrame()

        context = df.groupby(["hour_of_day", "device_type"]).agg(
            context_impressions=("user_id", "count"),
            context_ctr=("click", "mean"),
        ).reset_index()
        context["context_ctr"] = context["context_ctr"].fillna(0)
        return context
