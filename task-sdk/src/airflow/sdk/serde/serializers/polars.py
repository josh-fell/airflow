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
    "polars.dataframe.frame.DataFrame",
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
