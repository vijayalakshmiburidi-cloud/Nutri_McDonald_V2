import pandas as pd


def run_cleandata_pipeline():
    print("📖 Loading raw dataset: India_MenuD.csv...")
    df = pd.read_csv("data_pipeline/Knowledgebase/India_MenuD.csv", encoding="cp1252")
    print(f"Total rows: {len(df)} | Total columns: {len(df.columns)}")

    df["product_des"] =(
    df["product_des"]
    .fillna("")
    .astype(str)
    .str.strip()
   
    )

    df = df[
    ~df["product_des"].str.lower().isin([""])
    ]

    rag_df = df.drop_duplicates(
    subset=["product_family"],
    keep="first"
    )

    # Save out the intermediate artifact
    output_path = "data_pipeline/Knowledgebase/India_MenuD_Clean.csv"
    rag_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\n Clean dataset saved to '{output_path}'")

    print("Original usable rows:", len(df))
    print("Unique product descriptions:", len(rag_df))

if __name__ == "__main__":
    run_cleandata_pipeline()
