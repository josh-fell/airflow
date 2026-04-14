import polars as pl
import tempfile
import os

# Test 1: Absolute path reference
print("=" * 60)
print("Test 1: Serialize with absolute path")
print("=" * 60)

with tempfile.TemporaryDirectory() as tmpdir:
    test_file = os.path.join(tmpdir, "test.parquet")

    # Create test data
    df = pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]})
    df.write_parquet(test_file)

    # Create LazyFrame with absolute path
    lazy = pl.scan_parquet(test_file).filter(pl.col("value") > 15)

    print(f"Original file path: {test_file}")
    print(f"File exists: {os.path.exists(test_file)}")

    # Serialize
    serialized = lazy.serialize()
    print(f"Serialized size: {len(serialized)} bytes")

    # Deserialize while file still exists
    deserialized = pl.LazyFrame.deserialize(serialized)
    result = deserialized.collect()
    print(f"Result while file exists: {result}")

# File is now deleted (tmpdir cleaned up)
print(f"\nFile exists after tmpdir cleanup: {os.path.exists(test_file)}")

# Try to collect from deserialized LazyFrame after file is deleted
try:
    result_after_delete = deserialized.collect()
    print(f"Result after file deleted: {result_after_delete}")
except Exception as e:
    print(f"Error after file deleted: {type(e).__name__}: {e}")

# Test 2: S3/cloud path reference (simulated)
print("\n" + "=" * 60)
print("Test 2: Serialize with S3 path (simulated)")
print("=" * 60)

# Create a LazyFrame with an S3 path (won't actually scan, just build query plan)
try:
    lazy_s3 = pl.scan_parquet("s3://my-bucket/data.parquet").filter(pl.col("x") > 10)
    print(f"LazyFrame with S3 path created (no scan yet)")

    serialized_s3 = lazy_s3.serialize()
    print(f"Serialized S3 LazyFrame: {len(serialized_s3)} bytes")

    deserialized_s3 = pl.LazyFrame.deserialize(serialized_s3)
    print(f"Deserialized S3 LazyFrame successfully")
    print(f"Query plan preserved: {deserialized_s3}")
except Exception as e:
    print(f"Error: {type(e).__name__}: {e}")
