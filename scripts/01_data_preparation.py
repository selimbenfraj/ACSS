
from pathlib import Path
import re
import sys
import pandas as pd
import numpy as np

# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mlops.mlflow.tracking import log_artifact, log_metrics, start_experiment_run

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MULTI_PATH = RAW_DIR / "multilingual_tickets" / "dataset-tickets-multi-lang3-4k.csv"
CUSTOMER_PATH = RAW_DIR / "customer_tickets" / "customer_support_tickets.csv"


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def load_datasets():

    if not MULTI_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {MULTI_PATH}")

    if not CUSTOMER_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {CUSTOMER_PATH}")

    multilingual = pd.read_csv(MULTI_PATH)
    customer = pd.read_csv(CUSTOMER_PATH)

    print("\n========== DATASET INFORMATION ==========")

    print("\nMultilingual tickets:")
    print("Shape:", multilingual.shape)
    print(multilingual.columns.tolist())

    print("\nCustomer support tickets:")
    print("Shape:", customer.shape)
    print(customer.columns.tolist())

    return multilingual, customer


# ============================================================
# 3. GENERAL TEXT CLEANING
# ============================================================

def clean_text(value):

    if pd.isna(value):
        return ""

    text = str(value)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_categories(df, columns, lowercase=None):

    lowercase = lowercase or []

    for column in columns:

        if column not in df.columns:
            continue

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        if column in lowercase:
            df[column] = df[column].str.lower()

    return df


# ============================================================
# 4. CUSTOMER DATA ANONYMIZATION
# ============================================================

def anonymize_text(value):

    text = clean_text(value)

    # Email addresses
    text = re.sub(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        "[EMAIL]",
        text,
        flags=re.IGNORECASE
    )

    # Phone-like numbers
    text = re.sub(
        r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)",
        "[PHONE]",
        text
    )

    return text


# ============================================================
# 5. MULTILINGUAL DATASET PREPARATION
# ============================================================

def prepare_multilingual(df):

    print("\nPreparing multilingual dataset...")

    df = df.copy()

    # Clean textual columns
    for column in ["subject", "body", "answer"]:

        if column in df.columns:
            df[column] = df[column].apply(clean_text)

    # Normalize categorical columns
    df = normalize_categories(
        df,
        ["type", "queue", "priority", "language", "business_type"],
        lowercase=["priority", "language"]
    )

    # Remove completely empty tag columns
    tag_columns = [
        col for col in df.columns
        if re.fullmatch(r"tag_\d+", col)
    ]

    empty_tags = [
        col for col in tag_columns
        if df[col].isna().all()
    ]

    df = df.drop(columns=empty_tags)

    # Remove exact duplicate records
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)

    print("Duplicates removed:", before - len(df))

    # Create internal identifier
    df.insert(
        0,
        "ticket_id",
        [f"ML-{i:05d}" for i in range(1, len(df) + 1)]
    )

    df["source_dataset"] = "multilingual_support_tickets"

    # Combine subject and body
    df["ticket_text"] = (
        df["subject"].fillna("").astype(str)
        + "\n\n"
        + df["body"].fillna("").astype(str)
    ).str.strip()

    return df


# ============================================================
# 6. CUSTOMER DATASET PREPARATION
# ============================================================

def prepare_customer(df):

    print("\nPreparing customer dataset...")

    df = df.copy()

    # Remove direct identifiers
    df = df.drop(
        columns=["Customer Name", "Customer Email"],
        errors="ignore"
    )

    # Clean and anonymize text
    for column in [
        "Ticket Subject",
        "Ticket Description",
        "Resolution"
    ]:

        if column in df.columns:
            df[column] = df[column].apply(anonymize_text)

    # Normalize categories
    df = normalize_categories(
        df,
        [
            "Ticket Type",
            "Ticket Status",
            "Ticket Priority",
            "Ticket Channel",
            "Product Purchased"
        ]
    )

    # Convert dates
    date_columns = [
        "Date of Purchase",
        "First Response Time",
        "Time to Resolution"
    ]

    for column in date_columns:

        if column in df.columns:
            df[column] = pd.to_datetime(
                df[column],
                errors="coerce"
            )

    # Rename columns
    rename_map = {
        "Ticket ID": "ticket_id",
        "Customer Age": "customer_age",
        "Customer Gender": "customer_gender",
        "Product Purchased": "product_purchased",
        "Date of Purchase": "date_of_purchase",
        "Ticket Type": "ticket_type",
        "Ticket Subject": "ticket_subject",
        "Ticket Description": "ticket_description",
        "Ticket Status": "ticket_status",
        "Resolution": "resolution",
        "Ticket Priority": "ticket_priority",
        "Ticket Channel": "ticket_channel",
        "First Response Time": "first_response_timestamp",
        "Time to Resolution": "resolution_timestamp",
        "Customer Satisfaction Rating": "customer_satisfaction_rating"
    }

    df = df.rename(columns=rename_map)

    # Remove exact duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)

    print("Duplicates removed:", before - len(df))

    df["source_dataset"] = "customer_support_tickets"

    # Combine subject and description
    df["ticket_text"] = (
        df["ticket_subject"].fillna("").astype(str)
        + "\n\n"
        + df["ticket_description"].fillna("").astype(str)
    ).str.strip()

    return df


# ============================================================
# 7. CREATE COMMON TICKET SCHEMA
# ============================================================

def create_common_schema(multilingual, customer):

    multi_common = pd.DataFrame({

        "source_dataset": "multilingual_support_tickets",

        "ticket_id": multilingual["ticket_id"],

        "ticket_text": multilingual["ticket_text"],

        "category_label": multilingual["type"],

        "routing_label": multilingual["queue"],

        "priority_label": multilingual["priority"],

        "language": multilingual["language"],

        "status": pd.NA,

        "channel": pd.NA

    })

    customer_common = pd.DataFrame({

        "source_dataset": "customer_support_tickets",

        "ticket_id": customer["ticket_id"].astype(str),

        "ticket_text": customer["ticket_text"],

        "category_label": customer["ticket_type"],

        "routing_label": pd.NA,

        "priority_label": customer["ticket_priority"],

        "language": pd.NA,

        "status": customer["ticket_status"],

        "channel": customer["ticket_channel"]

    })

    common = pd.concat(
        [multi_common, customer_common],
        ignore_index=True
    )

    return common


# ============================================================
# 8. DATA QUALITY REPORT
# ============================================================

def generate_quality_report(df, dataset_name):

    report = pd.DataFrame({

        "column": df.columns,

        "dtype": [
            str(df[col].dtype)
            for col in df.columns
        ],

        "missing_count": [
            df[col].isna().sum()
            for col in df.columns
        ],

        "missing_percentage": [
            round(df[col].isna().mean() * 100, 2)
            for col in df.columns
        ],

        "unique_values": [
            df[col].nunique()
            for col in df.columns
        ]

    })

    output = PROCESSED_DIR / f"quality_report_{dataset_name}.csv"

    report.to_csv(output, index=False)

    print(f"\nQuality report saved: {output.name}")


# ============================================================
# 9. EXPORT PREPARED DATASETS
# ============================================================

def export_datasets(multilingual, customer, common):

    multilingual.to_csv(
        PROCESSED_DIR / "multilingual_tickets_cleaned.csv",
        index=False,
        encoding="utf-8-sig"
    )

    customer.to_csv(
        PROCESSED_DIR / "customer_tickets_cleaned_anonymized.csv",
        index=False,
        encoding="utf-8-sig"
    )

    common.to_csv(
        PROCESSED_DIR / "support_tickets_common_schema.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # Model-ready datasets
    multi_columns = [
        "ticket_id", "ticket_text", "type",
        "queue", "priority", "language", "business_type"
    ]

    multi_columns = [
        c for c in multi_columns
        if c in multilingual.columns
    ]

    multilingual[multi_columns].to_csv(
        PROCESSED_DIR / "multilingual_tickets_model_ready.csv",
        index=False,
        encoding="utf-8-sig"
    )

    customer_columns = [
        "ticket_id", "ticket_text", "ticket_type",
        "ticket_priority", "ticket_status",
        "ticket_channel", "customer_satisfaction_rating"
    ]

    customer_columns = [
        c for c in customer_columns
        if c in customer.columns
    ]

    customer[customer_columns].to_csv(
        PROCESSED_DIR / "customer_tickets_model_ready.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nAll datasets exported successfully.")


# ============================================================
# 10. MAIN PIPELINE
# ============================================================

def main():

    with start_experiment_run(
        "auto_triage",
        run_name="ticket-data-preparation",
        parameters={
            "pipeline": "scripts/01_data_preparation.py",
            "dataset_version": "current-local-inputs",
            "anonymization_enabled": True,
            "raw_examples_logged": False,
        },
        tags={"acss.pipeline_stage": "data-preparation"},
    ) as run:
        multilingual_raw, customer_raw = load_datasets()

        multilingual_clean = prepare_multilingual(
            multilingual_raw
        )

        customer_clean = prepare_customer(
            customer_raw
        )

        common = create_common_schema(
            multilingual_clean,
            customer_clean
        )

        export_datasets(
            multilingual_clean,
            customer_clean,
            common
        )

        generate_quality_report(
            multilingual_clean,
            "multilingual"
        )

        generate_quality_report(
            customer_clean,
            "customer"
        )

        log_metrics({
            "rows_source_a": len(multilingual_clean),
            "rows_source_b": len(customer_clean),
            "rows_combined": len(common),
            "duplicates_removed_source_a": len(multilingual_raw) - len(multilingual_clean),
            "duplicates_removed_source_b": len(customer_raw) - len(customer_clean),
        })

        # These reports contain aggregate schema and quality counts, not ticket rows.
        log_artifact(str(PROCESSED_DIR / "quality_report_multilingual.csv"), "quality")
        log_artifact(str(PROCESSED_DIR / "quality_report_customer.csv"), "quality")

    print("\n========== FINAL SUMMARY ==========")

    print("Multilingual tickets:", len(multilingual_clean))
    print("Customer tickets:", len(customer_clean))
    print("Unified tickets:", len(common))

    print("\nPreparation completed successfully!")
    print(f"MLflow run: {run.info.run_id}")


if __name__ == "__main__":
    main()
