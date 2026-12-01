"""Convert the three H&M CSV files once into compact Parquet files for Colab.

Result: hm_parquet/articles.parquet, customers.parquet and transactions.parquet
- customer_id: 64-digit hex text becomes a uint64 number (its last 16 hex digits), the same in both files
- FN and Active become nullable booleans, missing values stay missing
- text columns become categories, except detail_desc, postal_code and customer_id_hex, which stay text
- numbers get the smallest data type that fits, the date is stored in milliseconds
  (it loads as datetime64, 8 bytes per value)
"""
import os
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# input folder with the Kaggle CSV files and output folder, both in the data/ folder of the repository
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
SOURCE_DIR = os.path.join(DATA_DIR, "hm_metadata")
TARGET_DIR = os.path.join(DATA_DIR, "hm_parquet")
os.makedirs(TARGET_DIR, exist_ok=True)

# only empty fields count as missing, otherwise pandas would read the real category value "None"
# (it appears twice in fashion_news_frequency) as a missing value
READ_OPTIONS = {"keep_default_na": False, "na_values": [""]}

# strong compression; use_dictionary stores repeated values only once
WRITE_OPTIONS = {"compression": "zstd", "compression_level": 9, "use_dictionary": True}


def hex_to_uint64(ids):
    """Turn a hex customer_id into a uint64 number. The last 16 hex digits are unique in the data."""
    # int(text, base=16) reads a hex number
    return ids.str[-16:].apply(int, base=16).astype("uint64")


# ---------- articles ----------
articles = pd.read_csv(os.path.join(SOURCE_DIR, "articles.csv"), **READ_OPTIONS)
articles["article_id"] = articles["article_id"].astype("int32")

for column in articles.columns:
    # the key and the free text stay as they are
    if column in ("article_id", "detail_desc"):
        continue

    if articles[column].dtype.kind in "iu":
        # integer column: smallest unsigned type that fits
        smaller = pd.to_numeric(articles[column], downcast="unsigned")

        # the type did not change if the column has negative values (for example -1);
        # then take the smallest signed type
        if smaller.dtype == articles[column].dtype:
            smaller = pd.to_numeric(articles[column], downcast="integer")
        articles[column] = smaller
    else:
        # every other column is text and becomes a category
        articles[column] = articles[column].astype("category")

articles.to_parquet(os.path.join(TARGET_DIR, "articles.parquet"), index=False, **WRITE_OPTIONS)
print("articles done:", articles.shape)


# ---------- customers ----------
customers = pd.read_csv(os.path.join(SOURCE_DIR, "customers.csv"), **READ_OPTIONS)

# keep the original id, then replace customer_id by its number
customers["customer_id_hex"] = customers["customer_id"]
customers["customer_id"] = hex_to_uint64(customers["customer_id"])
assert customers["customer_id"].is_unique, "two customers got the same customer_id"

# FN and Active hold only 1.0 or missing; a nullable boolean keeps the missing values,
# while fillna(0) would change the data
customers["FN"] = customers["FN"].astype("boolean")
customers["Active"] = customers["Active"].astype("boolean")
customers["age"] = customers["age"].astype("float32")

for column in ["club_member_status", "fashion_news_frequency"]:
    customers[column] = customers[column].astype("category")

# postal_code stays text: it has 352,899 different values, and as a category every groupby
# would create 352,899 groups; parquet compresses the column anyway
customers.to_parquet(os.path.join(TARGET_DIR, "customers.parquet"), index=False, **WRITE_OPTIONS)
print("customers done:", customers.shape)


# ---------- transactions (in chunks, so that the memory is enough) ----------
# fixed column types of the output file
schema = pa.schema([
    ("t_dat", pa.timestamp("ms")),
    ("customer_id", pa.uint64()),
    ("article_id", pa.int32()),
    ("price", pa.float32()),
    ("sales_channel_id", pa.int8()),
])
writer = pq.ParquetWriter(os.path.join(TARGET_DIR, "transactions.parquet"), schema, **WRITE_OPTIONS)

# read 2 million rows at a time
reader = pd.read_csv(
    os.path.join(SOURCE_DIR, "transactions_train.csv"),
    dtype={"customer_id": "str", "article_id": "int32",
           "price": "float32", "sales_channel_id": "int8"},
    parse_dates=["t_dat"],
    chunksize=2_000_000,
)

rows_written = 0
for chunk in reader:
    # the same customer_id numbers as in customers.parquet
    chunk["customer_id"] = hex_to_uint64(chunk["customer_id"])

    # columns in the order of the schema, without the pandas index
    table = pa.Table.from_pandas(chunk[schema.names], schema=schema, preserve_index=False)
    writer.write_table(table)

    rows_written += len(chunk)
    print(f"  {rows_written:,} rows", flush=True)

writer.close()
print("transactions done:", rows_written)


# size of every file in the output folder
for file in sorted(os.listdir(TARGET_DIR)):
    print(file, f"{os.path.getsize(os.path.join(TARGET_DIR, file)) / 1e6:.1f} MB")
