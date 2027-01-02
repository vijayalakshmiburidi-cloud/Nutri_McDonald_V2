
import os
import sys
import re
import pandas as pd

# Connect to project settings
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import chroma_client, embed_model


def push_descriptions_to_chromadb():

    clean_csv = "data_pipeline/Knowledgebase/India_MenuD_Clean.csv"

    if not os.path.exists(clean_csv):
        print(f"❌ Error: Missing '{clean_csv}'")
        return

    # 1. READ CLEANED DESCRIPTION DATA
    print("📖 Reading cleaned product descriptions...")
    df = pd.read_csv(clean_csv, encoding="utf-8")

    documents = []
    metadatas = []
    ids = []

    # 2. PREPARE TEXT AND METADATA
    for idx, row in df.iterrows():

        product = str(row["product_family"]).strip()
        description = str(row["product_des"]).strip()

        if not product or product.lower() == "nan":
            continue

        if description.lower() in [""]:
            continue

        # Create a stable product-family ID
        product_id = re.sub(r"[^a-z0-9]+", "_", product.lower()).strip("_")

        # Text that will be embedded
        document = (
            f"Product: {product}. "
            f"Description: {description}"
        )

        documents.append(document)

        metadatas.append({
            "product_family": product,
            "menu_item": str(row["Menu Items"])
        })

        ids.append(product_id)

    # Check IDs before adding records
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate product IDs found. Check product_family names.")

    if not documents:
        print("❌ No usable descriptions found!")
        return

    # 3. GENERATE EMBEDDINGS
    print(f"🧠 Generating embeddings for {len(documents)} product descriptions...")
    embeddings = embed_model.encode(documents).tolist()

    # 4. LOAD INTO A SEPARATE CHROMADB COLLECTION
    collection = chroma_client.get_or_create_collection(
        "mcdonalds_product_descriptions"
    )

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )
   

    print(f"✅ ChromaDB contains {collection.count()} description records!")

    # VERIFY INGESTION
    stored = collection.get(
    ids=ids,
    include=["documents", "embeddings"]
    )

    print("Expected records:", len(ids))
    print("Retrieved records:", len(stored["ids"]))

    if set(stored["ids"]) == set(ids):
       print("✅ All expected product IDs are stored!")

    if stored["embeddings"] is not None and len(stored["embeddings"]) > 0:
       print("Embedding dimensions:", len(stored["embeddings"][0]))
    
    
    print("🎉 Product description ingestion completed!")
    print("Total documents:", len(documents))
    print("Embedding dimensions:", len(embeddings[0]))
    print("Longest description:", max(len(doc) for doc in documents))


if __name__ == "__main__":
    push_descriptions_to_chromadb()