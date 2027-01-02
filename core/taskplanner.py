
# core/task_planner.py

import os
import json

from config.settings import groq_client, track_tokens

def plan_tasks(question, route):

    # No need to split simple questions for now
    if route != "BOTH":
        print("[Task Planner] No planning required")
        return None

    prompt = """
You are a task planner for a McDonald's nutrition chatbot.

Available tools:

SQL:
- Menu items and categories
- Calories, protein, fat, sugar, sodium, carbohydrates
- Counts, filtering, comparisons and rankings

RAG:
- Product descriptions
- Ingredients, toppings, sauces and preparation

Your job is to split the user's question into tasks.

Rules:
1. Use only SQL and RAG.
2. Create the minimum number of tasks needed.
3. For now, create a maximum of 2 tasks.
4. Each task must have:
   id, tool, question, depends_on.
5. Use depends_on = null for independent tasks.
6. Use depends_on = 1 if task 2 needs task 1's result.
7. SQL does NOT always come before RAG.
8. Do not invent product names or results.
9. Do not answer the user's question.
10. Return valid JSON only.
11. If multiple menu items may satisfy a condition,
    do not assume only one item matches.

12. Preserve possible multiple matches in the task questions.
    Do not select or invent a product during planning.

13. If the user asks which of two or more named products
has more or less of a nutritional metric, preserve the
comparison intent. Start the SQL task with "Compare",
not "Get".

Example 1:
Question: Give me calories and ingredients of McVeggie.

{
  "tasks": [
    {
      "id": 1,
      "tool": "SQL",
      "question": "Get calories of McVeggie",
      "depends_on": null
    },
    {
      "id": 2,
      "tool": "RAG",
      "question": "Get ingredients of McVeggie",
      "depends_on": null
    }
  ]
}

Example 2:
Question: What is inside the lowest-calorie burger?

{
  "tasks": [
    {
      "id": 1,
      "tool": "SQL",
      "question": "Identify lowest-calorie burger",
      "depends_on": null
    },
    {
      "id": 2,
      "tool": "RAG",
      "question": "Get ingredients of burger from task 1",
      "depends_on": 1
    }
  ]
}

Example 3:
Question: How many calories in the burger with tandoori sauce?

{
  "tasks": [
    {
      "id": 1,
      "tool": "RAG",
      "question": "Identify burger containing tandoori sauce",
      "depends_on": null
    },
    {
      "id": 2,
      "tool": "SQL",
      "question": "Get calories of burger from task 1",
      "depends_on": 1
    }
  ]
}

Example 4:
Question: Compare calories of McVeggie Burger and McAloo Tikki Burger

{
  "tasks": [
    {
      "id": 1,
      "tool": "SQL",
      "question": "Compare calories of McVeggie Burger and McAloo Tikki Burger",
      "depends_on": null
    },
    {
      "id": 2,
      "tool": "RAG",
      "question": "Get ingredients of the burger with higher calories from task 1",
      "depends_on": 1
    }
  ]
}
"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": prompt},
            {"role": "user", "content": question}
        ],
        temperature=0,
        reasoning_effort="low",
        max_completion_tokens=500,
        response_format={"type": "json_object"}
    )

    result = json.loads(response.choices[0].message.content)

    # Simple validation
    tasks = result.get("tasks", [])

    if not isinstance(tasks, list) or len(tasks) != 2:
        raise ValueError("Expected exactly 2 tasks")

    for i, task in enumerate(tasks, start=1):
        if task.get("id") != i:
            raise ValueError("Invalid task ID")

        if task.get("tool") not in ["SQL", "RAG"]:
            raise ValueError("Unknown tool")

        if not isinstance(task.get("question"), str) or not task["question"].strip():
            raise ValueError("Missing task question")

        expected_dep = None if i == 1 else [None, 1]

        if i == 1 and task.get("depends_on") is not None:
            raise ValueError("First task cannot have a dependency")

        if i == 2 and task.get("depends_on") not in expected_dep:
            raise ValueError("Invalid task dependency")

    print("[Task Planner] Tasks:", tasks)
    print("[Task Planner] Tokens:", response.usage.total_tokens)

    return result
