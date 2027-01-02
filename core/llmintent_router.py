
# core/llm_intent_router.py

import os
import json
from config.settings import groq_client, track_tokens


def route_question_llm(question):

    prompt = """
You are an intent router for a McDonald's menu chatbot.

The chatbot has two information sources:

SQL:
- Menu item names and categories
- Calories, protein, fat, sugar, sodium
- Counts, comparisons, rankings and filters

RAG:
- Product descriptions
- Ingredients, sauces, toppings and preparation

Choose ONE route:

SQL: Only structured menu or nutrition information is needed.
RAG: Only product description information is needed.
BOTH: Both structured and description information are needed.
CLARIFY: The request is ambiguous and needs clarification.
OUT_OF_SCOPE: The request is unrelated to menu or nutrition information.

Important rules:
- Classify the information requested, not the product name.
- If the user requests two information types, choose BOTH.
- Do not answer the question.
- Do not invent product information.
- If the product name is unfamiliar, still classify the intent.
- Return JSON only: {"route": "SQL"}

IMPORTANT NOTE: Some questions require multiple dependent steps.

If the user question has two intents or requires information from both sources,choose BOTH.

Before choosing SQL or RAG, check whether the
requested product is already identified.

If the product must first be identified using
the other tool, return BOTH.

This applies to both SQL to RAG and RAG to SQL.

When a product is described by an ingredient, sauce, or topping
rather than its exact name, check whether RAG must first identify
the product before SQL can retrieve its nutritional values.
If both steps are necessary, choose BOTH.

FINAL ROUTING CHECK:

Before returning SQL, ask:
Can SQL identify the requested menu item using only
menu_item, menu_category and nutrition columns?

If the product is identified only through its ingredients,
sauce, toppings or description, return BOTH when SQL
nutrition information is also requested.

SQL TO RAG DEPENDENCY CHECK:

If a product must first be selected using a nutritional
ranking, comparison, filter or count, and the user then
asks for its ingredients, sauce, toppings or description,
return BOTH.

Examples of this dependency include lowest-calorie,
highest-protein and highest-sodium products.

DATA AVAILABILITY RULE:

The SQL database contains menu names, categories,
calories, protein, fat, carbohydrates, sugar and sodium.

The RAG database contains product descriptions,
ingredients, sauces, toppings and preparation details.

The databases do not provide reliable menu prices.

If a question requires information not available in
either database, return OUT_OF_SCOPE.

Do not invent missing data.
"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question}
        ],
        temperature=0,
        reasoning_effort="low",
        max_completion_tokens=200,
        response_format={"type": "json_object"}
    )

    track_tokens(response, "LLM-Router")

    answer = response.choices[0].message.content

    result = json.loads(answer)

    decision = result.get("route", "REVIEW").upper()

    valid_routes = [
        "SQL", "RAG", "BOTH",
        "CLARIFY", "OUT_OF_SCOPE"
    ]

    if decision not in valid_routes:
        decision = "REVIEW"

    print("[LLM Router] Decision:", decision)
    print("[LLM Router] Tokens:", response.usage.total_tokens)

    return decision
