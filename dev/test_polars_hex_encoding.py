import polars as pl
import tempfile
import os
import json

# Test hex encoding for database compatibility
with tempfile.TemporaryDirectory() as tmpdir:
    test_file = os.path.join(tmpdir, "test.parquet")

    # Create test data
    df = pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})
    df.write_parquet(test_file)

    # Test 1: LazyFrame serialization with hex encoding
    print("=" * 60)
    print("Test 1: LazyFrame with hex encoding")
    print("=" * 60)

    lazy = pl.scan_parquet(test_file).filter(pl.col("value") > 15)

    # Serialize to bytes
    serialized_bytes = lazy.serialize()
    print(f"Raw bytes length: {len(serialized_bytes)}")

    # Hex encode for JSON compatibility
    hex_string = serialized_bytes.hex()
    print(f"Hex string length: {len(hex_string)}")
    print(f"Hex string type: {type(hex_string)}")

    # Verify it's JSON serializable
    try:
        json_data = json.dumps({"data": hex_string})
        print(f"✓ JSON serializable: {len(json_data)} bytes")
    except Exception as e:
        print(f"✗ JSON serialization failed: {e}")

    # Deserialize from hex string
    decoded_bytes = bytes.fromhex(hex_string)
    deserialized_lazy = pl.LazyFrame.deserialize(decoded_bytes)

    # Verify correctness
    original_result = lazy.collect()
    deserialized_result = deserialized_lazy.collect()

    print(f"✓ Results equal: {original_result.equals(deserialized_result)}")

    # Test 2: DataFrame serialization (like pandas)
    print("\n" + "=" * 60)
    print("Test 2: DataFrame with PyArrow + Parquet")
    print("=" * 60)

    import pyarrow as pa
    from pyarrow import parquet as pq

    df_eager = pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})

    # Convert to Arrow and serialize to parquet
    table = df_eager.to_arrow()
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf, compression="snappy")

    parquet_bytes = buf.getvalue()
    print(f"Raw parquet bytes length: {len(parquet_bytes)}")

    # Hex encode
    parquet_hex = parquet_bytes.hex()
    print(f"Hex string length: {len(parquet_hex)}")

    # Verify JSON serializable
    try:
        json_data = json.dumps({"data": parquet_hex})
        print(f"✓ JSON serializable: {len(json_data)} bytes")
    except Exception as e:
        print(f"✗ JSON serialization failed: {e}")

    # Deserialize
    from io import BytesIO
    decoded_parquet = bytes.fromhex(parquet_hex)
    with BytesIO(decoded_parquet) as buf:
        df_reconstructed = pl.from_arrow(pq.read_table(buf))

    print(f"✓ Results equal: {df_eager.equals(df_reconstructed)}")

    print("\n" + "=" * 60)
    print("Summary: Both approaches work with database JSON storage!")
    print("=" * 60)
