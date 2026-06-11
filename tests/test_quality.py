import pytest
import pandas as pd
import numpy as np
from data_quality.quality_checks import (
    SchemaComplianceCheck,
    NullCheck,
    DuplicateCheck,
    ValueRangeCheck,
)


class TestSchemaCompliance:
    def test_missing_columns(self):
        schema = {"user_id": "string", "click": "int", "ad_id": "string"}
        check = SchemaComplianceCheck(schema)
        df = pd.DataFrame({"user_id": ["a"], "click": [1]})
        result = check.run(df)
        assert result.passed is False
        assert "ad_id" in result.details["missing_columns"]


class TestNullCheck:
    def test_null_threshold(self):
        check = NullCheck(threshold=0.1)
        df = pd.DataFrame({"col": [1.0, None, 3.0, 4.0, 5.0]})
        result = check.run(df)
        assert result.passed is True

    def test_null_violation(self):
        check = NullCheck(threshold=0.1)
        df = pd.DataFrame({"col": [None, None, 3.0]})
        result = check.run(df)
        assert result.passed is False


class TestDuplicateCheck:
    def test_no_duplicates(self):
        check = DuplicateCheck(threshold=0.1)
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        result = check.run(df)
        assert result.passed is True

    def test_duplicates_exceed(self):
        check = DuplicateCheck(threshold=0.1)
        df = pd.DataFrame({"a": [1, 1, 1, 1], "b": [2, 2, 2, 2]})
        result = check.run(df)
        assert result.passed is False


class TestValueRange:
    def test_in_range(self):
        check = ValueRangeCheck({"age": (0, 120)})
        df = pd.DataFrame({"age": [25, 30, 45]})
        result = check.run(df)
        assert result.passed is True

    def test_out_of_range(self):
        check = ValueRangeCheck({"age": (0, 120)})
        df = pd.DataFrame({"age": [25, 200, 45]})
        result = check.run(df)
        assert result.passed is False
