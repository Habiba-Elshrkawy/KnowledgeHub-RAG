
import pandas as pd
from datasets import load_dataset
from pathlib import Path

# 1. Load dataset
dataset = load_dataset("rajpurkar/squad")

train_df = dataset["train"].to_pandas()
validation_df = dataset["validation"].to_pandas()

# 2. Combine examples
all_df = pd.concat(
    [train_df, validation_df],
    ignore_index=True
)

# 3. Create unique documents
documents_df = (
    all_df[["title", "context"]]
    .drop_duplicates(subset=["context"])
    .reset_index(drop=True)
)

# 4. Generate document IDs
documents_df.insert(
    0,
    "document_id",
    range(1, len(documents_df) + 1)
)

# 5. Map each QA example to its document
context_to_id = dict(
    zip(documents_df["context"], documents_df["document_id"])
)

all_df["document_id"] = all_df["context"].map(context_to_id)

# 6. Prepare evaluation questions
evaluation_df = validation_df.copy()

evaluation_df["document_id"] = (
    evaluation_df["context"].map(context_to_id)
)

evaluation_df["expected_answer"] = (
    evaluation_df["answers"].apply(
        lambda answer: answer["text"][0]
        if len(answer["text"]) > 0
        else None
    )
)

evaluation_df = evaluation_df[
    ["id", "document_id", "question", "expected_answer"]
]

# 7. Prepare QA examples
qa_df = all_df[
    ["id", "document_id", "question", "answers"]
].copy()

qa_df["expected_answer"] = qa_df["answers"].apply(
    lambda answer: answer["text"][0]
    if len(answer["text"]) > 0
    else None
)

qa_df.drop(columns=["answers"], inplace=True)

# 8. Create output directory
output_dir = Path("data")
output_dir.mkdir(exist_ok=True)

# 9. Save files
documents_df.to_csv(
    output_dir / "documents.csv",
    index=False,
    encoding="utf-8-sig"
)

evaluation_df.to_csv(
    output_dir / "evaluation_questions.csv",
    index=False,
    encoding="utf-8-sig"
)

qa_df.to_csv(
    output_dir / "qa_examples.csv",
    index=False,
    encoding="utf-8-sig"
)

# 10. Print results
print("Data preparation completed!")

print("Documents:", len(documents_df))
print("Evaluation questions:", len(evaluation_df))
print("QA examples:", len(qa_df))

print("\nMissing document IDs:")
print(all_df["document_id"].isna().sum())

print("\nOutput files:")
print(list(output_dir.iterdir()))


