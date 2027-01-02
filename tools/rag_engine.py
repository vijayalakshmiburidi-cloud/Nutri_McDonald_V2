# tools/rag_engine.py
# Import shared assets from our config module
from config.settings import collection, embed_model, groq_client, track_tokens

def rag_tool(question, sql_context=None):
    """
    Queries ChromaDB vectors to find relevant menu background details,
    combines them with any exact SQL data, and formats a natural answer.
    """
     # Retrieve top 3 description documents
    fetch_limit = 3

    # Generate embeddings for the question
    q_vector = embed_model.encode([question]).tolist()


    print("[RAG] Collection:", collection.name)
    print("[RAG] Stored records:", collection.count())
    
    # Query the database for the top 3 matches
    results = collection.query(
        query_embeddings=q_vector,
        n_results=fetch_limit,
    )

    print("\n[RAG] Retrieved documents:")

    for i, doc in enumerate(results["documents"][0]):
      print(f"\nRank {i + 1}:")
      print(doc)

    chunks = results["documents"][0] if results["documents"] else []
    
    context = "\n---\n".join(chunks)

    full_context =  f"Product Descriptions:\n{context}"
   
    if sql_context:
        full_context += f"\n\nExact Data:\n{sql_context}"

    prompt = f"""McDonald's India assistant.


Context:
{full_context}

Rules:
- Answer using only the supplied context.
- Use the description of the product asked about.
- Do not mix ingredients or sauces from different products.
- If the requested product is not present in the context, say the information is unavailable.
- If SQL data is provided, use it for nutritional values.
- Keep the answer concise.

Question: {question}
Answer:"""


    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    track_tokens(response, "RAG")

    answer = response.choices[0].message.content.strip()
    print("[RAG] Answer representation:", repr(answer))
    return answer
