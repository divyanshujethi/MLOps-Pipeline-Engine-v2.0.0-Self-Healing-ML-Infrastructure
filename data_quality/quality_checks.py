import logging
from typing import Dict, List, Optional, Any
from datetime import datetime

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


class QualityCheckResult:
    def __init__(self, check_name: str, passed: bool, severity: str = "warn"):
        self.check_name = check_name
        self.passed = passed
        self.severity = severity
        self.details: Dict = {}
        self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict:
        return {
            "check": self.check_name,
            "passed": self.passed,
            "severity": self.severity,
            "details": self.details,
            "timestamp": self.timestamp,
        }


class SchemaComplianceCheck:
    def __init__(self, expected_schema: Dict[str, str]):
        self.expected_schema = expected_schema

    def run(self, df: pd.DataFrame) -> QualityCheckResult:
        result = QualityCheckResult("schema_compliance", True, severity="error")
        missing = []
        type_mismatch = []

        for col, expected_type in self.expected_schema.items():
            if col not in df.columns:
                missing.append(col)
                continue

            actual_dtype = str(df[col].dtype)
            expected_dtype = self._map_type(expected_type)
            if expected_dtype and expected_dtype not in actual_dtype:
                type_mismatch.append(f"{col}: expected {expected_dtype}, got {actual_dtype}")

        errors = []
        if missing:
            errors.append(f"Missing columns: {missing}")
        if type_mismatch:
            errors.append(f"Type mismatches: {type_mismatch}")

        result.passed = len(errors) == 0
        result.details = {"missing_columns": missing, "type_mismatches": type_mismatch, "errors": errors}
        return result

    def _map_type(self, type_name: str) -> Optional[str]:
        mapping = {
            "string": "object",
            "int": "int",
            "float": "float",
            "double": "float",
            "long": "int",
            "boolean": "bool",
        }
        return mapping.get(type_name)


class NullCheck:
    def __init__(self, threshold: float = 0.05):
        self.threshold = threshold

    def run(self, df: pd.DataFrame) -> QualityCheckResult:
        result = QualityCheckResult("null_check", True, severity="warn")
        null_rates = {}
        violations = []

        for col in df.columns:
            rate = float(df[col].isnull().mean())
            null_rates[col] = rate
            if rate > self.threshold:
                violations.append(f"{col}: {rate:.2%}")

        result.passed = len(violations) == 0
        result.details = {"null_rates": null_rates, "violations": violations, "threshold": self.threshold}
        return result


class DuplicateCheck:
    def __init__(self, threshold: float = 0.1, subset: Optional[List[str]] = None):
        self.threshold = threshold
        self.subset = subset

    def run(self, df: pd.DataFrame) -> QualityCheckResult:
        result = QualityCheckResult("duplicate_check", True, severity="warn")
        dup_rate = float(df.duplicated(subset=self.subset).mean())
        result.passed = dup_rate <= self.threshold
        result.details = {"duplicate_rate": dup_rate, "threshold": self.threshold}
        return result


class ValueRangeCheck:
    def __init__(self, ranges: Dict[str, tuple]):
        self.ranges = ranges

    def run(self, df: pd.DataFrame) -> QualityCheckResult:
        result = QualityCheckResult("value_range_check", True, severity="error")
        violations = []

        for col, (min_val, max_val) in self.ranges.items():
            if col in df.columns:
                out_of_range = df[(df[col] < min_val) | (df[col] > max_val)]
                if len(out_of_range) > 0:
                    violations.append(
                        f"{col}: {len(out_of_range)} values outside [{min_val}, {max_val}]"
                    )

        result.passed = len(violations) == 0
        result.details = {"violations": violations}
        return result


class DistributionShiftCheck:
    def __init__(self, psi_threshold: float = 0.1):
        self.psi_threshold = psi_threshold
        self.reference_stats: Dict[str, Any] = {}

    def set_reference(self, df: pd.DataFrame):
        for col in df.select_dtypes(include=[np.number]).columns:
            self.reference_stats[col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "hist": np.histogram(df[col].dropna(), bins=10)[0].tolist(),
            }

    def run(self, df: pd.DataFrame) -> QualityCheckResult:
        result = QualityCheckResult("distribution_shift", True, severity="warn")
        shifts = []

        for col, ref in self.reference_stats.items():
            if col not in df.columns:
                continue
            current_mean = float(df[col].mean())
            mean_shift = abs(current_mean - ref["mean"]) / (ref["std"] + 1e-10)
            if mean_shift > 1.0:
                shifts.append(f"{col}: mean shifted {mean_shift:.2f} std")

        result.passed = len(shifts) == 0
        result.details = {"shifts": shifts, "threshold_std": 1.0}
        return result


class DataQualityEngine:
    def __init__(self, config: dict):
        self.config = config
        self.checks = self._init_checks()

    def _init_checks(self) -> List:
        check_configs = self.config.get("data_quality", {}).get("checks", [])
        checks = []
        expected_schema = {}
        ranges = {}
        unique_cols = []

        source = self.config.get("sources", {}).get("click_logs", {})
        for field in source.get("schema", []):
            expected_schema[field["name"]] = field["type"]

        for cc in check_configs:
            if cc["type"] == "schema_compliance":
                checks.append(SchemaComplianceCheck(expected_schema))
            elif cc["type"] == "null_check":
                checks.append(NullCheck(threshold=cc.get("threshold", 0.05)))
            elif cc["type"] == "duplicate_check":
                checks.append(DuplicateCheck(threshold=cc.get("threshold", 0.1)))
            elif cc["type"] == "distribution_shift":
                checks.append(DistributionShiftCheck(psi_threshold=cc.get("threshold_psi", 0.1)))
            elif cc["type"] == "value_range":
                checks.append(ValueRangeCheck(ranges))
            elif cc["type"] == "unique_constraint":
                unique_cols = cc.get("columns", [])

        return checks

    def run_all(self, df: pd.DataFrame) -> List[QualityCheckResult]:
        results = []
        for check in self.checks:
            try:
                result = check.run(df)
                results.append(result)
                level = "ERROR" if not result.passed and result.severity == "error" else "WARN"
                if not result.passed:
                    logger.warning(f"[{level}] {result.check_name}: {result.details}")
            except Exception as e:
                logger.error(f"Check {check.__class__.__name__} failed: {e}")
                r = QualityCheckResult(check.__class__.__name__, False, severity="error")
                r.details = {"error": str(e)}
                results.append(r)
        return results

    def summary(self, results: List[QualityCheckResult]) -> Dict:
        total = len(results)
        passed = sum(1 for r in results if r.passed)
        failed = total - passed
        errors = sum(1 for r in results if not r.passed and r.severity == "error")
        warnings = failed - errors

        return {
            "total_checks": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "warnings": warnings,
            "overall": "pass" if errors == 0 else "fail",
            "timestamp": datetime.now().isoformat(),
        }
