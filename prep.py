
import pandas as pd
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def load_raw(path):
    """Load the original customer CSV without changing its values."""
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )

# AI-assisted (ChatGPT), checked by me.
def clean_customers(raw):
    # Create a copy so the original DataFrame is not modified
    df = raw.copy()

    # R1: Remove spaces from every value
    for column in df.columns:
        df[column] = df[column].str.strip()

    # R2: Convert plan and area_type into Title Case
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Remove Rs and commas from monthly_fee
    fee = (
        df["monthly_fee"]
        .str.replace("Rs", "", case=False, regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(fee).astype(int)

    # R4: Convert Yes/No into 1/0 and remove other values
    df["churned"] = df["churned"].str.lower().map(
        {"yes": 1, "no": 0}
    )
    df = df.dropna(subset=["churned"]).copy()
    df["churned"] = df["churned"].astype(int)

    # R5: Remove duplicate customer IDs, keeping the first
    df = df.drop_duplicates(
        subset=["customer_id"], keep="first"
    ).copy()

    # R6: Keep only valid whole-number tenure values >= 1
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    valid_tenure = (
        tenure.notna()
        & tenure.ge(1)
        & tenure.mod(1).eq(0)
    )
    df = df.loc[valid_tenure].copy()
    df["tenure_months"] = tenure.loc[df.index].astype(int)

    # R7: Convert average speed into numbers
    # Missing values remain NaN
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert the three columns into integers
    int_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in int_columns:
        df[column] = pd.to_numeric(df[column]).astype(int)

    # Return original column order with a fresh index
    return df[raw.columns].reset_index(drop=True)

# AI-assisted (ChatGPT), checked by me.
def churn_rate_by(df, column):
    """Calculate churn percentage for each group."""
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )

# AI-assisted (ChatGPT), checked by me.
def main(argv=None):
    # Get the command-line arguments
    args = sys.argv[1:] if argv is None else argv

    # Use the given path or the default CSV path
    input_path = args[0] if args else "data/customers.csv"

    # Load and clean the customer data
    raw = load_raw(input_path)
    clean = clean_customers(raw)

    # Create the output folder
    output_dir = Path("out")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the cleaned customer data
    clean.to_csv(output_dir / "customers_clean.csv", index=False)

    # Calculate churn rates
    payment_rates = churn_rate_by(clean, "payment_mode")
    calls_rates = churn_rate_by(clean, "support_calls_last_3m")

    # Create two charts side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    payment_rates.plot(kind="bar", ax=axes[0])
    axes[0].set_title("Churn Rate by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].tick_params(axis="x", rotation=0)

    calls_rates.plot(kind="bar", ax=axes[1])
    axes[1].set_title("Churn Rate by Support Calls")
    axes[1].set_xlabel("Support Calls")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].tick_params(axis="x", rotation=0)

    fig.tight_layout()
    fig.savefig(output_dir / "eda.png", dpi=150)
    plt.close(fig)


# AI-assisted (ChatGPT), checked by me.
    # Additional chart: Churn rate by plan
    fig2, ax2 = plt.subplots(figsize=(7, 5))

    churn_rate_by(clean, "plan").plot(
        kind="bar", ax=ax2
    )

    ax2.set_title("Churn Rate by Plan")
    ax2.set_xlabel("Plan")
    ax2.set_ylabel("Churn Rate (%)")
    ax2.tick_params(axis="x", rotation=0)

    fig2.tight_layout()
    fig2.savefig(output_dir / "churn_by_plan.png", dpi=150)
    plt.close(fig2)


    # Print exactly four required lines
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(
        f"Missing avg_speed_mbps: "
        f"{clean['avg_speed_mbps'].isna().sum()}"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
