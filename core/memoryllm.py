
# core/memory_test.py
# Experimental conversation memory. Keep core/memory.py unchanged.

import re
from config.settings import groq_client, track_tokens


def resolve_context_with_memory(question, conversation_history):
    """Rewrite a follow-up as a standalone question using recent history."""

    # No history means there is nothing to resolve.
    if not conversation_history:
        return question

    # Skip the Groq call for questions without reference words.
    has_reference = re.search(
        r"\b(it|its|that|those|this|they|them)\b|\bthe same\b",
        question.lower()
    )

    if not has_reference:
        return question

    # Use only the last two conversation turns.
    history_str = ""
    for i, turn in enumerate(conversation_history[-2:], 1):
        history_str += (
            f"Turn {i} - User: {turn.get('original_question', '')}\n"
            f"Agent: {str(turn.get('answer', ''))[:150]}\n"
        )

    prompt = f"""Context Resolver:
Rewrite the user's follow-up question so it can stand alone.

History:
{history_str}

Question: {question}

Rules:
1. Replace pronouns with the menu item or category clearly mentioned in history.
2. Keep the original user's intent unchanged.
3. If the reference is unclear, return the original question unchanged.
4. Do not invent product names or missing details.
5. Return ONLY the resolved question.

Resolved Question:"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    track_tokens(response, "Resolver")

    resolved = response.choices[0].message.content.strip()

    if not resolved:
        return question

    if resolved != question:
        print(f"[Memory] '{question}' -> '{resolved}'")

    return resolved
