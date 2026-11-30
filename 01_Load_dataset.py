
from datasets import load_dataset
import pandas as pd

# 1. Load SQuAD dataset
dataset = load_dataset("rajpurkar/squad")

# 2. Convert splits to DataFrames
train_df = dataset["train"].to_pandas()
validation_df = dataset["validation"].to_pandas()

print("Train shape:", train_df.shape)
print("Validation shape:", validation_df.shape)

# 3. Inspect columns
print("\nColumns:")
print(train_df.columns.tolist())

# 4. Inspect one example
print("\nFirst example:")
print(train_df.iloc[0].to_dict())

# 5. Combine both splits
all_df = pd.concat(
    [train_df, validation_df],
    ignore_index=True
)

# 6. Remove duplicated contexts
documents_df = (
    all_df[["title", "context"]]
    .drop_duplicates(subset=["context"])
    .reset_index(drop=True)
)

print("\nTotal QA examples:", len(all_df))
print("Unique documents:", len(documents_df))
print("Duplicated contexts:", len(all_df) - len(documents_df))

# 7. Inspect document length
documents_df["text_length"] = (
    documents_df["context"].str.len()
)

print("\nDocument statistics:")
print(documents_df["text_length"].describe())
