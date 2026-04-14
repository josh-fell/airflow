import polars as pl
import tempfile
import os

# Create a test parquet file
with tempfile.TemporaryDirectory() as tmpdir:
    test_file = os.path.join(tmpdir, "test.parquet")

    # Create and write test data
    df = pl.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "value": [10, 20, 30, 40, 50],
        "category": ["A", "B", "A", "B", "C"]
    })
    df.write_parquet(test_file)

    # Create a LazyFrame with some operations
    lazy = pl.scan_parquet(test_file).filter(pl.col("value") > 20).select(["id", "category"])

    print("LazyFrame created:")
    print(lazy)
    print(f"\nLazyFrame type: {type(lazy)}")

    # Check if serialize method exists
    print(f"\nHas serialize method: {hasattr(lazy, 'serialize')}")

    if hasattr(lazy, 'serialize'):
        # Try to serialize
        try:
            serialized = lazy.serialize()
            print(f"\nSerialized type: {type(serialized)}")
            print(f"Serialized length: {len(serialized)} bytes")

            # Try to deserialize
            if hasattr(pl.LazyFrame, 'deserialize'):
                deserialized = pl.LazyFrame.deserialize(serialized)
                print(f"\nDeserialized type: {type(deserialized)}")

                # Collect both to compare
                original_result = lazy.collect()
                deserialized_result = deserialized.collect()

                print("\nOriginal result:")
                print(original_result)
                print("\nDeserialized result:")
                print(deserialized_result)

                # Check if they're equal
                print(f"\nResults equal: {original_result.equals(deserialized_result)}")
            else:
                print("\nLazyFrame.deserialize method not found")

        except Exception as e:
            print(f"\nError during serialization: {e}")
    else:
        print("\nserialize method not found on LazyFrame")
        print(f"\nAvailable methods containing 'serial': {[m for m in dir(lazy) if 'serial' in m.lower()]}")
