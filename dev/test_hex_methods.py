import pyarrow as pa
from pyarrow import parquet as pq
import polars as pl

# Test what .hex() returns in different contexts

print("=" * 60)
print("Test 1: Regular bytes.hex()")
print("=" * 60)
test_bytes = b"hello world"
hex_result = test_bytes.hex()
print(f"Type: {type(hex_result)}")
print(f"Value: {hex_result}")
print(f"Is str: {isinstance(hex_result, str)}")

print("\n" + "=" * 60)
print("Test 2: PyArrow buffer.getvalue().hex()")
print("=" * 60)
df = pl.DataFrame({"a": [1, 2, 3]})
table = df.to_arrow()
buf = pa.BufferOutputStream()
pq.write_table(table, buf, compression="snappy")

buffer_value = buf.getvalue()
print(f"buffer_value type: {type(buffer_value)}")
print(f"buffer_value length: {len(buffer_value)}")

# Try hex encoding
hex_encoded = buffer_value.hex()
print(f"hex_encoded type: {type(hex_encoded)}")
print(f"Is str: {isinstance(hex_encoded, str)}")

# Check if we need .decode()
if isinstance(hex_encoded, bytes):
    hex_string = hex_encoded.decode("utf-8")
    print(f"After decode type: {type(hex_string)}")
else:
    hex_string = hex_encoded
    print("No decode needed - already string")

print(f"Final hex_string type: {type(hex_string)}")
print(f"First 50 chars: {hex_string[:50]}")

print("\n" + "=" * 60)
print("Test 3: LazyFrame.serialize().hex()")
print("=" * 60)
import tempfile
import os

with tempfile.TemporaryDirectory() as tmpdir:
    test_file = os.path.join(tmpdir, "test.parquet")
    df.write_parquet(test_file)

    lazy = pl.scan_parquet(test_file)
    serialized = lazy.serialize()

    print(f"serialized type: {type(serialized)}")
    hex_lazy = serialized.hex()
    print(f"hex_lazy type: {type(hex_lazy)}")
    print(f"Is str: {isinstance(hex_lazy, str)}")
