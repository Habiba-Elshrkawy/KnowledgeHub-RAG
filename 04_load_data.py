import pandas as pd
import pyodbc

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# =====================================
# 1. Database Connection
# =====================================

driver = [
    d for d in pyodbc.drivers()
    if "SQL Server" in d
][-1]

connection_url = URL.create(
    "mssql+pyodbc",
    host=".",
    database="KnowledgeHubDB",
    query={
        "driver": driver,
        "trusted_connection": "yes",
        "TrustServerCertificate": "yes"
    }
)

# تعديل 1: قفل fast_executemany
engine = create_engine(connection_url, fast_executemany=False)


# =====================================
# 2. Load CSV Files
# =====================================

# تعديل 2: قراءة كل حاجة كنص ومنع pandas من تحويل "NA"/"None"/"null" لـ NaN
documents_df = pd.read_csv(
    "data/documents.csv",
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False
)

evaluation_df = pd.read_csv(
    "data/evaluation_questions.csv",
    encoding="utf-8-sig",
    dtype=str,
    keep_default_na=False
)

# document_id لازم يرجع رقم صحيح
evaluation_df["document_id"] = evaluation_df["document_id"].astype(int)

print("Documents in CSV:", len(documents_df))
print("Evaluation questions in CSV:", len(evaluation_df))


# =====================================
# 3. Insert Data into SQL Server
# =====================================

BATCH_SIZE = 1000

def insert_in_batches(connection, statement, records):
    for i in range(0, len(records), BATCH_SIZE):
        connection.execute(statement, records[i:i + BATCH_SIZE])


with engine.begin() as connection:

    # Check Documents table
    documents_count = connection.execute(
        text("SELECT COUNT(*) FROM Documents")
    ).scalar()

    if documents_count == 0:

        insert_documents = text("""
            INSERT INTO Documents (title, context)
            VALUES (:title, :context)
        """)

        records = documents_df[
            ["title", "context"]
        ].to_dict(orient="records")

        insert_in_batches(connection, insert_documents, records)

        print("Documents inserted successfully!")

    else:
        print("Documents already exist. Skipping insertion.")


    # Check EvaluationQuestions table
    questions_count = connection.execute(
        text("SELECT COUNT(*) FROM EvaluationQuestions")
    ).scalar()

    if questions_count == 0:

        insert_questions = text("""
            INSERT INTO EvaluationQuestions (
                source_question_id,
                document_id,
                question,
                expected_answer
            )
            VALUES (
                :source_question_id,
                :document_id,
                :question,
                :expected_answer
            )
        """)

        records = evaluation_df.rename(
            columns={"id": "source_question_id"}
        )[
            [
                "source_question_id",
                "document_id",
                "question",
                "expected_answer"
            ]
        ].to_dict(orient="records")

        # تعديل 3: إدخال على دفعات
        insert_in_batches(connection, insert_questions, records)

        print("Evaluation questions inserted successfully!")

    else:
        print("Evaluation questions already exist. Skipping insertion.")


    # =====================================
    # 4. Save Ingestion Log
    # =====================================

    final_documents_count = connection.execute(
        text("SELECT COUNT(*) FROM Documents")
    ).scalar()

    final_questions_count = connection.execute(
        text("SELECT COUNT(*) FROM EvaluationQuestions")
    ).scalar()

    insert_log = text("""
        INSERT INTO IngestionLogs (
            operation,
            status,
            records_processed
        )
        VALUES (
            :operation,
            :status,
            :records_processed
        )
    """)

    connection.execute(
        insert_log,
        {
            "operation": "Initial Data Ingestion",
            "status": "Success",
            "records_processed": (
                final_documents_count + final_questions_count
            )
        }
    )


# =====================================
# 5. Final Verification
# =====================================

with engine.connect() as connection:

    for table in [
        "Documents",
        "EvaluationQuestions",
        "IngestionLogs"
    ]:

        count = connection.execute(
            text(f"SELECT COUNT(*) FROM {table}")
        ).scalar()

        print(f"{table}: {count}")


engine.dispose()
print("Data ingestion completed!")