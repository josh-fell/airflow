# Polars XCom Serializer Design

**Date:** 2026-03-03
**Author:** Josh Fell
**Status:** Approved

## Overview

Add native XCom serialization support for polars DataFrames and LazyFrames, enabling efficient data passing between Airflow tasks. This provides a modern alternative to pandas with better performance characteristics and enables advanced lazy execution patterns.

## Motivation

Polars is a high-performance DataFrame library built on Apache Arrow, offering:
- Faster query execution than pandas (written in Rust)
- Better memory efficiency through lazy evaluation
- Native support for lazy query plans via LazyFrame

Currently, users must manually serialize polars objects or convert to pandas, losing performance benefits. Native serialization will:
1. Enable seamless polars usage in Airflow DAGs
2. Support lazy execution patterns across task boundaries
3. Maintain consistency with existing pandas serializer patterns

## Design

### Architecture

Single serializer module: `task-sdk/src/airflow/sdk/serde/serializers/polars.py`

Supports two object types:
- **DataFrame (eager):** Materialized data, serialized using PyArrow + Parquet
- **LazyFrame (lazy):** Query plan, serialized using polars native `.serialize()`

### Serialization Strategies

#### DataFrame Serialization (PyArrow + Parquet)

**Format:** PyArrow + Parquet with Snappy compression (consistent with pandas)

**Rationale:**
- XCom data is persisted storage (metadata DB or object store), not ephemeral transfer
- Parquet is the industry standard for columnar data at rest
- Enables inspection via DuckDB, pandas, polars, BI tools
- Works seamlessly with object storage backends (S3, GCS, Azure)
- Consistent with pandas serializer implementation

**Implementation:**
```python
def serialize(o: object) -> tuple[U, str, int, bool]:
    import polars as pl
    import pyarrow as pa
    from pyarrow import parquet as pq

    if not isinstance(o, pl.DataFrame):
        return "", "", 0, False

    # Convert to Arrow, write to Parquet
    table = o.to_arrow()
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf, compression="snappy")

    # Hex encode for JSON compatibility
    return buf.getvalue().hex().decode("utf-8"), qualname(o), __version__, True

def deserialize(cls: type, version: int, data: object) -> pl.DataFrame:
    # Validation omitted for brevity
    parquet_bytes = bytes.fromhex(data)
    with BytesIO(parquet_bytes) as buf:
        return pl.from_arrow(pq.read_table(buf))
```

**Size characteristics:**
- Small DataFrame (1K rows): ~50KB → 100KB hex-encoded
- Medium DataFrame (10K rows): ~500KB → 1MB hex-encoded
- Large DataFrame (100K rows): ~10MB → 20MB hex-encoded (triggers object store)

#### LazyFrame Serialization (Native Query Plan)

**Format:** Polars native query plan serialization

**Rationale:**
- LazyFrames are query plans, not data - serialize the plan itself
- Enables lazy execution patterns across task boundaries
- Memory-efficient pipelines: intermediate tasks don't materialize data
- Query optimization across task boundaries
- Polars provides built-in `.serialize()` / `.deserialize()` methods

**Implementation:**
```python
def serialize(o: object) -> tuple[U, str, int, bool]:
    import polars as pl

    if not isinstance(o, pl.LazyFrame):
        return "", "", 0, False

    # Serialize query plan
    query_plan_bytes = o.serialize()

    # Hex encode for JSON compatibility
    return query_plan_bytes.hex(), qualname(o), __version__, True

def deserialize(cls: type, version: int, data: object) -> pl.LazyFrame:
    # Validation omitted for brevity
    query_plan_bytes = bytes.fromhex(data)
    return pl.LazyFrame.deserialize(query_plan_bytes)
```

**Size characteristics:**
- LazyFrame query plan: ~1-5KB (regardless of data size)
- Always fits in database, no object store needed

### Lazy Execution Benefits

LazyFrame serialization enables memory-efficient pipeline patterns:

**Traditional (Eager) Approach:**
```python
@task
def extract():
    df = pl.read_parquet("s3://data.parquet")  # Loads 10GB
    return df.filter(...)  # Materializes, serializes 10GB

@task
def transform(df):
    return df.group_by("user").agg(...)  # Materializes, serializes 100MB
```

**Lazy Approach:**
```python
@task
def extract():
    lazy = pl.scan_parquet("s3://data.parquet")  # Just query plan
    return lazy.filter(...)  # Serializes ~1KB

@task
def transform(lazy_df):
    return lazy_df.group_by("user").agg(...)  # Still ~1KB

@task
def execute(lazy_df):
    lazy_df.collect()  # Single optimized execution
```

**Advantages:**
- Intermediate tasks use minimal memory (just query plans)
- Smaller workers for orchestration tasks
- Larger worker only for final execution task
- Polars optimizer sees full query across tasks

### Database Compatibility

XCom `value` column is `JSON` type (JSONB on PostgreSQL), requiring JSON-serializable data.

**Solution:** Hex encoding converts bytes → strings
- DataFrame: Parquet bytes → hex string
- LazyFrame: Query plan bytes → hex string
- Overhead: 2x size (acceptable for XCom use case)

**Works with all backends:**
- Default (BaseXCom): Stores in database
- Object Storage Backend: Routes large values to S3/GCS automatically

## Implementation Details

### Module Structure

```
task-sdk/src/airflow/sdk/serde/serializers/polars.py
```

Single module handling both DataFrame and LazyFrame, following existing patterns (pandas.py, numpy.py).

### Dependency Management

Add polars to dev dependencies (consistent with pandas):

```toml
[dependency-groups]
dev = [
    # ... existing deps
    "polars>=1.0.0; python_version <\"3.13\"",
    "polars>=1.30.0; python_version >=\"3.13\""
]
```

- Optional dependency (not required by task-sdk)
- Lazy imports with TYPE_CHECKING guards
- Only works when user has polars installed

### Serializer Registration

Auto-discovered by `task-sdk/src/airflow/sdk/serde/__init__.py`:

```python
serializers = [
    "polars.core.frame.DataFrame",
    "polars.lazyframe.frame.LazyFrame",
]
deserializers = serializers
```

### Version Management

Start with version 1 for both types:
- Allows future format changes
- Version field enables migration paths
- Version validation on deserialize

## Considerations & Gotchas

### 1. LazyFrame Data Source Accessibility

**Issue:** LazyFrame query plans reference external data sources (files, S3, databases).

**Requirement:** Data sources must be accessible from all workers.

**Good:**
```python
lazy = pl.scan_parquet("s3://shared-bucket/data.parquet")  # ✅ S3 accessible from all workers
```

**Bad:**
```python
lazy = pl.scan_parquet("/tmp/local_file.parquet")  # ❌ Local path, fails on different worker
```

**Mitigation:**
- Document clearly in docstrings and user documentation
- Add helpful error messages on deserialization failure
- Recommend S3/GCS/shared storage in examples

### 2. LazyFrame Execution Environment

**Critical:** `.collect()` happens in destination task, not during serialization.

**Implications:**
- Destination task needs credentials for data sources
- Destination task needs appropriate worker size for data materialization
- Query optimization benefits from seeing full pipeline

**Documentation:**
- Emphasize execution timing in examples
- Show worker sizing patterns
- Explain credential requirements

### 3. Object Storage Backend Configuration

**For large DataFrames:**
- Users should configure `xcom_objectstorage_threshold`
- Without object store, large DataFrames bloat database
- Object store backend automatically handles threshold routing

**Example configuration:**
```ini
[core]
xcom_backend = airflow.providers.common.io.xcom.backend.XComObjectStorageBackend

[common.io]
xcom_objectstorage_path = s3://conn_id@mybucket/xcom
xcom_objectstorage_threshold = 1048576  # 1MB
xcom_objectstorage_compression = gzip
```

### 4. Hex Encoding Overhead

**Trade-off:** 2x size increase (1 byte → 2 hex chars)

**Analysis:**
- LazyFrame: 1KB → 2KB (negligible)
- Small DataFrame: 50KB → 100KB (acceptable)
- Large DataFrame: 10MB → 20MB (triggers object store)

**Verdict:** Acceptable overhead for XCom use case.

### 5. Polars Version Compatibility

**DataFrame:** PyArrow format is stable across versions
**LazyFrame:** Query plan format may change between polars versions

**Recommendation:**
- Pin polars versions in production for LazyFrame usage
- Version field allows future migrations
- Document version compatibility requirements

## Testing Strategy

### Unit Tests

**DataFrame tests:**
- Round-trip serialization (small, medium, large)
- Null handling
- All data types (int, float, string, date, list, struct)
- Version validation
- Error cases (wrong type, corrupt data)

**LazyFrame tests:**
- Round-trip serialization
- Query plan preservation
- File path references
- S3 path references
- Error cases

**Common tests:**
- Hex encoding correctness
- JSON compatibility
- Version mismatches
- Type validation

### Integration Tests

**With database backend:**
- Store/retrieve via XCom
- Database type compatibility (PostgreSQL, MySQL, SQLite)

**With object storage backend:**
- Threshold boundary conditions
- Large DataFrame routing to object store
- Object store retrieval

**Lazy execution patterns:**
- Multi-task lazy pipeline
- Query optimization verification
- Error handling for missing sources

## Documentation

### User Documentation

**Topics to cover:**
1. When to use DataFrame vs LazyFrame
2. Object storage backend setup for large DataFrames
3. LazyFrame data source accessibility requirements
4. Memory efficiency benefits of LazyFrame
5. Example lazy pipeline pattern
6. Polars version pinning recommendations

**Example:**
```python
# Memory-efficient lazy pipeline
@task
def build_query():
    return pl.scan_parquet("s3://data/*.parquet").filter(pl.col("date") > "2024-01-01")

@task
def add_transformations(lazy_df):
    return lazy_df.join(...).group_by(...).agg(...)

@task(executor_config={"memory": "16GB"})  # Large worker for execution
def materialize(lazy_df):
    return lazy_df.collect()  # Single optimized query
```

### Docstrings

Add comprehensive docstrings to serializer module:
- LazyFrame data source requirements
- Execution environment notes
- Version compatibility notes
- Examples for both DataFrame and LazyFrame

### Newsfragment

```rst
Add polars DataFrame and LazyFrame XCom serializers. DataFrames use PyArrow + Parquet for persistent storage compatibility. LazyFrames serialize query plans enabling memory-efficient pipelines with lazy execution across task boundaries. Requires polars package installed.
```

## Alternatives Considered

### Alternative 1: IPC Format for DataFrame

**Considered:** Use polars native `write_ipc()` instead of PyArrow + Parquet

**Rejected because:**
- IPC is designed for streaming/ephemeral transfer
- Parquet is industry standard for data at rest
- XCom storage is persistent (DB or object store)
- Parquet enables external inspection (DuckDB, BI tools)
- Consistency with pandas approach

**Trade-off:** IPC is 2-5x faster, but consistency and inspectability outweigh performance for XCom use case.

### Alternative 2: Auto-Materialize LazyFrame

**Considered:** Automatically call `.collect()` when serializing LazyFrame

**Rejected because:**
- Defeats the purpose of lazy evaluation
- Loses memory efficiency benefits
- Hidden behavior (users don't know it materialized)
- Removes differentiation from pandas

**Better:** Explicit LazyFrame support with documented requirements.

### Alternative 3: Raise Error on LazyFrame

**Considered:** Only support DataFrame, error on LazyFrame

**Rejected because:**
- Polars has built-in `.serialize()` / `.deserialize()` for query plans
- Lazy execution is a key polars differentiator
- Enables advanced memory-efficient patterns
- User's concerns about data source accessibility are addressable

**Better:** Support both, document requirements clearly.

## Success Criteria

1. ✅ DataFrame round-trip serialization works
2. ✅ LazyFrame round-trip serialization works
3. ✅ Compatible with all database backends (PostgreSQL, MySQL, SQLite)
4. ✅ Compatible with object storage backend
5. ✅ Test coverage >90%
6. ✅ Documentation complete with examples
7. ✅ Follows pandas serializer patterns
8. ✅ Helpful error messages for common issues

## Future Enhancements

1. **Polars Series support:** Add serialization for single-column Series
2. **LazyFrame validation helper:** Check data sources are accessible before serialization
3. **Compression options:** Allow users to configure Parquet compression (zstd, lz4)
4. **Streaming support:** Investigate streaming large DataFrames to object store

## References

- [XCom Documentation](airflow-core/docs/core-concepts/xcoms.rst)
- [Object Storage Backend](providers/common/io/docs/xcom_backend.rst)
- [Pandas Serializer](task-sdk/src/airflow/sdk/serde/serializers/pandas.py)
- [Polars Documentation](https://pola-rs.github.io/polars/)
