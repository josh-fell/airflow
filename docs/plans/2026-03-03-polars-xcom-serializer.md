# Polars XCom Serializer Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add native XCom serialization support for polars DataFrames and LazyFrames

**Architecture:** Single serializer module following pandas pattern. DataFrame uses PyArrow + Parquet (consistent with pandas). LazyFrame uses polars native query plan serialization. Both hex-encode for JSON database compatibility.

**Tech Stack:** polars, pyarrow, pytest, breeze (for tests)

---

## Task 1: Add polars to dev dependencies

**Files:**
- Modify: `task-sdk/pyproject.toml:202-204`

**Step 1: Add polars to dev dependency group**

Open `task-sdk/pyproject.toml` and modify the `dev` dependency group:

```toml
dev = [
    "apache-airflow-providers-common-sql",
    "apache-airflow-providers-standard",
    "apache-airflow-devel-common",
    "pandas>=2.1.2; python_version <\"3.13\"",
    "pandas>=2.2.3; python_version >=\"3.13\"",
    "polars>=1.0.0; python_version <\"3.13\"",
    "polars>=1.30.0; python_version >=\"3.13\"",
]
```

**Step 2: Verify dependencies can be resolved**

Run: `uv lock --project task-sdk`
Expected: Lock file updates successfully without conflicts

**Step 3: Commit**

```bash
git add task-sdk/pyproject.toml
git commit -m "Add polars to task-sdk dev dependencies

Enables testing of polars DataFrame and LazyFrame serializers.
Follows same pattern as pandas (optional dev dependency).

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Task 2: Create polars serializer module (DataFrame only)

**Files:**
- Create: `task-sdk/src/airflow/sdk/serde/serializers/polars.py`

**Step 1: Create polars serializer with DataFrame support**

Create `task-sdk/src/airflow/sdk/serde/serializers/polars.py`:

```python
#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""
Polars serializer for XCom.

This module provides serialization support for polars DataFrames and LazyFrames:

- **DataFrame**: Eager evaluation, serialized using PyArrow + Parquet format
  (consistent with pandas serializer). Suitable for materialized data.

- **LazyFrame**: Lazy evaluation, serialized using polars native query plan
  serialization. Enables memory-efficient pipelines where query plans are
  passed between tasks and executed once at the end.

.. note::
    LazyFrame query plans reference external data sources (S3, databases, files).
    These sources must be accessible from all Airflow workers. Local file paths
    will fail when executing on different workers.

.. warning::
    For large DataFrames, configure the object storage XCom backend to avoid
    bloating the metadata database. See the common.io provider documentation.

Examples
--------
DataFrame serialization (eager):

>>> import polars as pl
>>> df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
>>> # Automatically serialized when returned from @task
>>> @task
>>> def get_data():
>>>     return df

LazyFrame serialization (lazy):

>>> @task
>>> def build_query():
>>>     # Query plan serialized, data not loaded
>>>     return pl.scan_parquet("s3://bucket/data.parquet").filter(pl.col("x") > 10)
>>>
>>> @task
>>> def transform(lazy_df):
>>>     # Still a query plan, no data loaded
>>>     return lazy_df.group_by("category").agg(pl.col("value").sum())
>>>
>>> @task(executor_config={"memory": "16GB"})
>>> def execute(lazy_df):
>>>     # Execute optimized query across all operations
>>>     return lazy_df.collect()
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from airflow.sdk.module_loading import qualname

# Lazy loading for performance reasons
serializers = [
    "polars.core.frame.DataFrame",
]
deserializers = serializers

if TYPE_CHECKING:
    import polars as pl

    from airflow.sdk.serde import U

__version__ = 1


def serialize(o: object) -> tuple[U, str, int, bool]:
    """
    Serialize a polars DataFrame to hex-encoded Parquet format.

    Uses PyArrow and Parquet with Snappy compression (consistent with pandas
    serializer). The binary Parquet data is hex-encoded to ensure JSON
    compatibility with XCom database storage.

    Parameters
    ----------
    o : object
        Object to serialize. Must be a polars DataFrame.

    Returns
    -------
    tuple[U, str, int, bool]
        A tuple of (hex_encoded_data, classname, version, success).
        Returns ("", "", 0, False) if object is not a polars DataFrame.
    """
    import polars as pl
    import pyarrow as pa
    from pyarrow import parquet as pq

    if not isinstance(o, pl.DataFrame):
        return "", "", 0, False

    # Convert polars DataFrame to Arrow table
    table = o.to_arrow()

    # Write to Parquet with Snappy compression
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf, compression="snappy")

    # Hex encode for JSON compatibility (doubles size but necessary for database storage)
    return buf.getvalue().hex().decode("utf-8"), qualname(o), __version__, True


def deserialize(cls: type, version: int, data: object) -> pl.DataFrame:
    """
    Deserialize a polars DataFrame from hex-encoded Parquet format.

    Parameters
    ----------
    cls : type
        Expected class type (must be polars.core.frame.DataFrame).
    version : int
        Serialization version. Must be <= __version__.
    data : object
        Hex-encoded Parquet data string.

    Returns
    -------
    polars.DataFrame
        Reconstructed DataFrame.

    Raises
    ------
    TypeError
        If version is too new, class is wrong, or data type is invalid.
    """
    if version > __version__:
        raise TypeError(f"serialized {version} of {qualname(cls)} > {__version__}")

    import polars as pl

    if cls is not pl.DataFrame:
        raise TypeError(f"do not know how to deserialize {qualname(cls)}")

    if not isinstance(data, str):
        raise TypeError(f"serialized {qualname(cls)} has wrong data type {type(data)}")

    from io import BytesIO

    from pyarrow import parquet as pq

    # Decode hex to bytes
    with BytesIO(bytes.fromhex(data)) as buf:
        # Read Parquet and convert to polars DataFrame
        df = pl.from_arrow(pq.read_table(buf))

    return df
```

**Step 2: Run import check**

Run: `breeze run python -c "from airflow.sdk.serde.serializers import polars; print('Import successful')"`
Expected: "Import successful"

**Step 3: Commit**

```bash
git add task-sdk/src/airflow/sdk/serde/serializers/polars.py
git commit -m "Add polars DataFrame serializer

Implements PyArrow + Parquet serialization for polars DataFrames,
consistent with pandas serializer pattern. Hex-encodes binary data
for JSON database compatibility.

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Task 3: Add DataFrame serialization tests

**Files:**
- Modify: `task-sdk/tests/task_sdk/serde/test_serializers.py:258-289` (add after test_pandas section)

**Step 1: Write DataFrame round-trip test**

Add to `test_serializers.py` after the pandas tests section (around line 289):

```python
    def test_polars_dataframe(self):
        import polars as pl

        i = pl.DataFrame(data={"col1": [1, 2], "col2": [3, 4]})
        e = serialize(i)
        d = deserialize(e)
        assert i.equals(d)
```

**Step 2: Run test to verify it passes**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py::TestSerializers::test_polars_dataframe -xvs`
Expected: PASS

**Step 3: Write test for serialize function directly**

Add test after previous test:

```python
    def test_polars_serializers(self):
        from airflow.sdk.serde.serializers.polars import serialize

        import polars as pl

        df = pl.DataFrame({"a": [1, 2, 3]})
        data, classname, version, success = serialize(df)
        assert success is True
        assert classname == "polars.core.frame.DataFrame"
        assert version == 1
        assert isinstance(data, str)
        assert len(data) > 0

        # Non-DataFrame returns empty
        assert serialize(123) == ("", "", 0, False)
```

**Step 4: Run test to verify it passes**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py::TestSerializers::test_polars_serializers -xvs`
Expected: PASS

**Step 5: Write test for deserialize error cases**

Add test after previous test:

```python
    @pytest.mark.parametrize(
        ("klass", "version", "data", "msg"),
        [
            (pl.DataFrame, 999, "", r"serialized 999 of polars.core.frame.DataFrame > 1"),  # version too new
            (
                pl.DataFrame,
                1,
                123,
                r"serialized polars.core.frame.DataFrame has wrong data type .*<class 'int'>",
            ),  # bad payload type
            (str, 1, "", r"do not know how to deserialize builtins.str"),  # bad class
        ],
    )
    def test_polars_deserialize_errors(self, klass, version, data, msg):
        from airflow.sdk.serde.serializers.polars import deserialize

        import polars as pl

        with pytest.raises(TypeError, match=msg):
            deserialize(klass, version, data)
```

**Step 6: Run test to verify it passes**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py::TestSerializers::test_polars_deserialize_errors -xvs`
Expected: PASS

**Step 7: Commit**

```bash
git add task-sdk/tests/task_sdk/serde/test_serializers.py
git commit -m "Add tests for polars DataFrame serialization

Tests cover:
- Round-trip serialization
- Serialize function directly
- Deserialize error cases (version, type, class)

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Task 4: Add LazyFrame support to serializer

**Files:**
- Modify: `task-sdk/src/airflow/sdk/serde/serializers/polars.py:32-34` (serializers list)
- Modify: `task-sdk/src/airflow/sdk/serde/serializers/polars.py:94-end` (add LazyFrame functions)

**Step 1: Add LazyFrame to serializers list**

Modify the serializers list around line 32:

```python
serializers = [
    "polars.core.frame.DataFrame",
    "polars.lazyframe.frame.LazyFrame",
]
```

**Step 2: Add LazyFrame serialize/deserialize functions**

Add at the end of the file (after DataFrame deserialize function):

```python


def serialize_lazyframe(o: object) -> tuple[U, str, int, bool]:
    """
    Serialize a polars LazyFrame to hex-encoded query plan.

    LazyFrames contain query plans, not materialized data. This function
    serializes the query plan using polars native `.serialize()` method,
    then hex-encodes it for JSON database compatibility.

    The query plan references external data sources (S3, files, databases).
    These sources must be accessible from all Airflow workers.

    Parameters
    ----------
    o : object
        Object to serialize. Must be a polars LazyFrame.

    Returns
    -------
    tuple[U, str, int, bool]
        A tuple of (hex_encoded_plan, classname, version, success).
        Returns ("", "", 0, False) if object is not a polars LazyFrame.

    Notes
    -----
    The serialized query plan is typically very small (1-5KB) regardless of
    the size of the underlying data. This enables memory-efficient pipelines
    where intermediate tasks only handle query plans.
    """
    import polars as pl

    if not isinstance(o, pl.LazyFrame):
        return "", "", 0, False

    # Serialize query plan using polars native method
    query_plan_bytes = o.serialize()

    # Hex encode for JSON compatibility
    return query_plan_bytes.hex(), qualname(o), __version__, True


def deserialize_lazyframe(cls: type, version: int, data: object) -> pl.LazyFrame:
    """
    Deserialize a polars LazyFrame from hex-encoded query plan.

    Parameters
    ----------
    cls : type
        Expected class type (must be polars.lazyframe.frame.LazyFrame).
    version : int
        Serialization version. Must be <= __version__.
    data : object
        Hex-encoded query plan string.

    Returns
    -------
    polars.LazyFrame
        Reconstructed LazyFrame with query plan.

    Raises
    ------
    TypeError
        If version is too new, class is wrong, data type is invalid, or
        query plan deserialization fails.

    Notes
    -----
    The LazyFrame references external data sources. Calling `.collect()` will
    fail if these sources are not accessible from the current worker.
    """
    if version > __version__:
        raise TypeError(f"serialized {version} of {qualname(cls)} > {__version__}")

    import polars as pl

    if cls is not pl.LazyFrame:
        raise TypeError(f"do not know how to deserialize {qualname(cls)}")

    if not isinstance(data, str):
        raise TypeError(f"serialized {qualname(cls)} has wrong data type {type(data)}")

    try:
        # Decode hex to bytes
        query_plan_bytes = bytes.fromhex(data)

        # Deserialize query plan using polars native method
        lazy = pl.LazyFrame.deserialize(query_plan_bytes)
    except Exception as e:
        raise TypeError(
            f"Failed to deserialize LazyFrame query plan. "
            f"Ensure polars version matches across workers and data sources "
            f"are accessible: {e}"
        ) from e

    return lazy


# Register both serialize functions (serde system will try them in order)
_original_serialize = serialize
serialize = lambda o: serialize_lazyframe(o) if serialize_lazyframe(o)[3] else _original_serialize(o)

# Register both deserialize functions
_original_deserialize = deserialize
deserialize = lambda cls, version, data: (
    deserialize_lazyframe(cls, version, data)
    if cls.__name__ == "LazyFrame"
    else _original_deserialize(cls, version, data)
)
```

**Step 3: Run import check**

Run: `breeze run python -c "from airflow.sdk.serde.serializers import polars; print('Import successful')"`
Expected: "Import successful"

**Step 4: Commit**

```bash
git add task-sdk/src/airflow/sdk/serde/serializers/polars.py
git commit -m "Add LazyFrame support to polars serializer

Implements native query plan serialization for polars LazyFrames.
Query plans are small (~1-5KB) regardless of data size, enabling
memory-efficient pipelines where intermediate tasks handle plans
rather than materialized data.

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Task 5: Add LazyFrame serialization tests

**Files:**
- Create: `dev/test_polars_lazyframe_serde.py` (test script)
- Modify: `task-sdk/tests/task_sdk/serde/test_serializers.py` (add tests)

**Step 1: Create manual test script for LazyFrame**

Create `dev/test_polars_lazyframe_serde.py`:

```python
import polars as pl
import tempfile
import os

from airflow.sdk.serde import serialize, deserialize

# Create test data
with tempfile.TemporaryDirectory() as tmpdir:
    test_file = os.path.join(tmpdir, "test.parquet")

    df = pl.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "value": [10, 20, 30, 40, 50],
        "category": ["A", "B", "A", "B", "C"]
    })
    df.write_parquet(test_file)

    # Create LazyFrame with query
    lazy = pl.scan_parquet(test_file).filter(pl.col("value") > 20).select(["id", "category"])

    print("Original LazyFrame:")
    print(lazy)

    # Serialize
    serialized = serialize(lazy)
    print(f"\nSerialized type: {type(serialized)}")
    print(f"Has __data__: {'__data__' in serialized}")

    # Deserialize
    deserialized = deserialize(serialized)
    print(f"\nDeserialized type: {type(deserialized)}")

    # Collect both
    original_result = lazy.collect()
    deserialized_result = deserialized.collect()

    print("\nOriginal result:")
    print(original_result)
    print("\nDeserialized result:")
    print(deserialized_result)

    print(f"\nResults equal: {original_result.equals(deserialized_result)}")
```

**Step 2: Run manual test**

Run: `breeze run python dev/test_polars_lazyframe_serde.py`
Expected: "Results equal: True"

**Step 3: Add LazyFrame round-trip test to test_serializers.py**

Add after the polars DataFrame tests:

```python
    def test_polars_lazyframe(self):
        import polars as pl
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = os.path.join(tmpdir, "test.parquet")

            # Create test data
            df = pl.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
            df.write_parquet(test_file)

            # Create LazyFrame
            lazy = pl.scan_parquet(test_file).filter(pl.col("col1") > 1)

            # Serialize and deserialize
            e = serialize(lazy)
            d = deserialize(e)

            # Verify it's a LazyFrame
            assert isinstance(d, pl.LazyFrame)

            # Collect and compare results
            assert lazy.collect().equals(d.collect())
```

**Step 4: Run test to verify it passes**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py::TestSerializers::test_polars_lazyframe -xvs`
Expected: PASS

**Step 5: Add LazyFrame serialize function test**

Add test after previous test:

```python
    def test_polars_lazyframe_serializers(self):
        from airflow.sdk.serde.serializers.polars import serialize_lazyframe

        import polars as pl
        import tempfile
        import os

        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = os.path.join(tmpdir, "test.parquet")
            df = pl.DataFrame({"a": [1, 2, 3]})
            df.write_parquet(test_file)

            lazy = pl.scan_parquet(test_file)
            data, classname, version, success = serialize_lazyframe(lazy)

            assert success is True
            assert classname == "polars.lazyframe.frame.LazyFrame"
            assert version == 1
            assert isinstance(data, str)
            assert len(data) > 0

            # Non-LazyFrame returns empty
            assert serialize_lazyframe(123) == ("", "", 0, False)
```

**Step 6: Run test to verify it passes**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py::TestSerializers::test_polars_lazyframe_serializers -xvs`
Expected: PASS

**Step 7: Add LazyFrame deserialize error test**

Add test after previous test:

```python
    @pytest.mark.parametrize(
        ("klass", "version", "data", "msg"),
        [
            (
                pl.LazyFrame,
                999,
                "",
                r"serialized 999 of polars.lazyframe.frame.LazyFrame > 1",
            ),  # version too new
            (
                pl.LazyFrame,
                1,
                123,
                r"serialized polars.lazyframe.frame.LazyFrame has wrong data type .*<class 'int'>",
            ),  # bad payload type
            (str, 1, "", r"do not know how to deserialize builtins.str"),  # bad class
        ],
    )
    def test_polars_lazyframe_deserialize_errors(self, klass, version, data, msg):
        from airflow.sdk.serde.serializers.polars import deserialize_lazyframe

        import polars as pl

        with pytest.raises(TypeError, match=msg):
            deserialize_lazyframe(klass, version, data)
```

**Step 8: Run test to verify it passes**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py::TestSerializers::test_polars_lazyframe_deserialize_errors -xvs`
Expected: PASS

**Step 9: Commit**

```bash
git add dev/test_polars_lazyframe_serde.py task-sdk/tests/task_sdk/serde/test_serializers.py
git commit -m "Add tests for polars LazyFrame serialization

Tests cover:
- Round-trip serialization with query plan preservation
- Serialize function directly
- Deserialize error cases (version, type, class)
- Manual verification script

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Task 6: Fix serializer registration

**Files:**
- Modify: `task-sdk/src/airflow/sdk/serde/serializers/polars.py` (refactor registration)

**Step 1: Identify registration issue**

The current approach with lambda functions won't work with the serde system's module-based registration. The serde system expects `serialize` and `deserialize` functions at module level that handle both types.

**Step 2: Refactor to unified serialize/deserialize functions**

Replace the registration code at the end of `polars.py` with:

```python
# Module-level serialize handles both DataFrame and LazyFrame
def serialize(o: object) -> tuple[U, str, int, bool]:
    """
    Serialize a polars DataFrame or LazyFrame.

    Parameters
    ----------
    o : object
        Object to serialize. Must be a polars DataFrame or LazyFrame.

    Returns
    -------
    tuple[U, str, int, bool]
        A tuple of (serialized_data, classname, version, success).
        Returns ("", "", 0, False) if object is neither type.
    """
    import polars as pl

    # Try LazyFrame first (more specific check)
    if isinstance(o, pl.LazyFrame):
        query_plan_bytes = o.serialize()
        return query_plan_bytes.hex(), qualname(o), __version__, True

    # Try DataFrame
    if isinstance(o, pl.DataFrame):
        import pyarrow as pa
        from pyarrow import parquet as pq

        table = o.to_arrow()
        buf = pa.BufferOutputStream()
        pq.write_table(table, buf, compression="snappy")
        return buf.getvalue().hex().decode("utf-8"), qualname(o), __version__, True

    return "", "", 0, False


def deserialize(cls: type, version: int, data: object) -> pl.DataFrame | pl.LazyFrame:
    """
    Deserialize a polars DataFrame or LazyFrame.

    Parameters
    ----------
    cls : type
        Expected class type (polars.core.frame.DataFrame or polars.lazyframe.frame.LazyFrame).
    version : int
        Serialization version. Must be <= __version__.
    data : object
        Serialized data (hex-encoded string).

    Returns
    -------
    polars.DataFrame | polars.LazyFrame
        Reconstructed object.

    Raises
    ------
    TypeError
        If version is too new, class is wrong, or data type is invalid.
    """
    if version > __version__:
        raise TypeError(f"serialized {version} of {qualname(cls)} > {__version__}")

    import polars as pl

    if not isinstance(data, str):
        raise TypeError(f"serialized {qualname(cls)} has wrong data type {type(data)}")

    # Deserialize LazyFrame
    if cls is pl.LazyFrame:
        try:
            query_plan_bytes = bytes.fromhex(data)
            return pl.LazyFrame.deserialize(query_plan_bytes)
        except Exception as e:
            raise TypeError(
                f"Failed to deserialize LazyFrame query plan. "
                f"Ensure polars version matches across workers and data sources "
                f"are accessible: {e}"
            ) from e

    # Deserialize DataFrame
    if cls is pl.DataFrame:
        from io import BytesIO

        from pyarrow import parquet as pq

        with BytesIO(bytes.fromhex(data)) as buf:
            return pl.from_arrow(pq.read_table(buf))

    raise TypeError(f"do not know how to deserialize {qualname(cls)}")
```

**Step 3: Remove old separate functions**

Delete the old `serialize_lazyframe` and `deserialize_lazyframe` functions and the registration lambda code.

**Step 4: Update tests to use module-level functions**

In `test_serializers.py`, update the import paths:
- Change `from airflow.sdk.serde.serializers.polars import serialize` to use module directly
- Change `from airflow.sdk.serde.serializers.polars import serialize_lazyframe` to `from airflow.sdk.serde.serializers.polars import serialize`
- Similar for deserialize

**Step 5: Run all polars tests**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py -k polars -xvs`
Expected: All tests PASS

**Step 6: Commit**

```bash
git add task-sdk/src/airflow/sdk/serde/serializers/polars.py task-sdk/tests/task_sdk/serde/test_serializers.py
git commit -m "Refactor polars serializer for proper registration

Unifies serialize/deserialize functions to handle both DataFrame
and LazyFrame at module level. This matches how the serde system
discovers and registers serializers.

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Task 7: Add comprehensive data type tests

**Files:**
- Modify: `task-sdk/tests/task_sdk/serde/test_serializers.py` (add data type tests)

**Step 1: Add DataFrame with various data types test**

Add test to `test_serializers.py`:

```python
    def test_polars_dataframe_various_types(self):
        import polars as pl
        from datetime import datetime, date

        i = pl.DataFrame({
            "int_col": [1, 2, 3],
            "float_col": [1.1, 2.2, 3.3],
            "str_col": ["a", "b", "c"],
            "bool_col": [True, False, True],
            "date_col": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)],
            "datetime_col": [
                datetime(2024, 1, 1, 12, 0),
                datetime(2024, 1, 2, 13, 0),
                datetime(2024, 1, 3, 14, 0),
            ],
            "null_col": [None, None, None],
        })

        e = serialize(i)
        d = deserialize(e)
        assert i.equals(d)
```

**Step 2: Run test to verify it passes**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py::TestSerializers::test_polars_dataframe_various_types -xvs`
Expected: PASS

**Step 3: Add empty DataFrame test**

Add test:

```python
    def test_polars_dataframe_empty(self):
        import polars as pl

        i = pl.DataFrame({"a": [], "b": []}, schema={"a": pl.Int64, "b": pl.Utf8})
        e = serialize(i)
        d = deserialize(e)
        assert i.equals(d)
```

**Step 4: Run test to verify it passes**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py::TestSerializers::test_polars_dataframe_empty -xvs`
Expected: PASS

**Step 5: Add large DataFrame test**

Add test:

```python
    def test_polars_dataframe_large(self):
        import polars as pl

        # Create a larger DataFrame (10k rows)
        i = pl.DataFrame({
            "id": range(10000),
            "value": [i * 1.5 for i in range(10000)],
            "category": [f"cat_{i % 100}" for i in range(10000)],
        })

        e = serialize(i)
        d = deserialize(e)
        assert i.equals(d)
```

**Step 6: Run test to verify it passes**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/test_serializers.py::TestSerializers::test_polars_dataframe_large -xvs`
Expected: PASS

**Step 7: Commit**

```bash
git add task-sdk/tests/task_sdk/serde/test_serializers.py
git commit -m "Add comprehensive data type tests for polars serializer

Tests cover:
- Various data types (int, float, string, bool, date, datetime, null)
- Empty DataFrames
- Large DataFrames (10k rows)

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Task 8: Add newsfragment

**Files:**
- Create: `airflow-core/newsfragments/XXXXX.feature.rst` (replace XXXXX with PR number)

**Step 1: Determine PR number**

Check if PR exists or use placeholder. For now, use a placeholder like `00000`.

**Step 2: Create newsfragment file**

Create `airflow-core/newsfragments/00000.feature.rst`:

```rst
Add polars DataFrame and LazyFrame XCom serializers. DataFrames use PyArrow + Parquet for persistent storage compatibility. LazyFrames serialize query plans enabling memory-efficient pipelines with lazy execution across task boundaries. Requires polars package installed.
```

**Step 3: Commit**

```bash
git add airflow-core/newsfragments/00000.feature.rst
git commit -m "Add newsfragment for polars XCom serializer

Documents new feature for release notes.

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Task 9: Run full test suite

**Files:**
- None (validation step)

**Step 1: Run all serde tests**

Run: `breeze run pytest task-sdk/tests/task_sdk/serde/ -xvs`
Expected: All tests PASS

**Step 2: Run static checks**

Run: `prek run --all-files`
Expected: All checks PASS

**Step 3: Run type checks on polars module**

Run: `breeze run mypy task-sdk/src/airflow/sdk/serde/serializers/polars.py`
Expected: No errors

**Step 4: If any failures, fix and re-run**

Address any failures from steps 1-3, commit fixes, and re-run until all pass.

---

## Task 10: Clean up test files and finalize

**Files:**
- Delete: `dev/test_polars_lazy_serialize.py`
- Delete: `dev/test_polars_lazy_path_handling.py`
- Delete: `dev/test_polars_hex_encoding.py`
- Delete: `dev/test_hex_methods.py`
- Delete: `dev/test_polars_lazyframe_serde.py`
- Delete: `.venv-polars-test/` (entire directory)

**Step 1: Remove test scripts**

Run: `rm -f dev/test_polars_*.py dev/test_hex_methods.py`
Expected: Files deleted

**Step 2: Remove test virtualenv**

Run: `rm -rf .venv-polars-test`
Expected: Directory deleted

**Step 3: Commit cleanup**

```bash
git add -A
git commit -m "Clean up polars serializer test artifacts

Removes temporary test scripts and virtualenv used during development.

Co-Authored-By: Claude Sonnet 4.5 <noreply@anthropic.com>"
```

---

## Task 11: Update branch name if needed

**Files:**
- None (git operation)

**Step 1: Check current branch name**

Run: `git branch --show-current`
Expected: Shows current branch name

**Step 2: If branch is not descriptive, rename it**

Current branch: `josh-fell/polars-xcoms`
This name is good (concise, describes feature). No rename needed.

**Step 3: If renamed, update remote**

If renamed: `git push origin -u <new-branch-name>`

---

## Success Criteria

After completing all tasks:

- ✅ polars added to dev dependencies
- ✅ DataFrame serialization works (PyArrow + Parquet)
- ✅ LazyFrame serialization works (native query plan)
- ✅ All tests pass (round-trip, error cases, data types)
- ✅ Type checks pass
- ✅ Static checks pass (prek)
- ✅ Newsfragment added
- ✅ Test artifacts cleaned up
- ✅ All code committed with descriptive messages

## Next Steps

After implementation:

1. **Review:** Use @superpowers:requesting-code-review to verify implementation
2. **PR:** Create pull request with design doc linked
3. **Documentation:** Add user-facing documentation with examples (future PR)
4. **Object Store Testing:** Test with XComObjectStorageBackend (future PR)
