
# core/orchestratorllm.py
import re
from core.llmintent_router import route_question_llm
from core.taskplanner import plan_tasks
from tools.sql_engine_test import sql_tool
from tools.rag_engine import rag_tool
from core.memoryllm import resolve_context_with_memory
from config.settings import groq_client, track_tokens,session_tokens, logger
import os
import json
from datetime import datetime



def format_final_answer(question, sql_result=None, rag_result=None):
    """Format SQL and/or RAG results into one final answer."""

    prompt = f"""You are a McDonald's India nutrition assistant.

Answer the user's question using ONLY the available tool results.

Rules:
1. Use SQL data for nutritional values, counts and comparisons.
2. Use RAG data for descriptions, ingredients, sauces and toppings.

3. Do not invent menu items or missing information.
4. Do not mix information belonging to different products.
5. Never display raw SQL, database tables, or column names.
6. For comparisons, explain the important differences.
7. Answer in 2 to 4 concise sentences.
8. Return only the answer intended for the user.
9. For ranking questions, treat the returned SQL result as the ranking answer. Do not say the ranking cannot be determined just because only one row is returned.


Question: {question}

SQL Result:
{sql_result if sql_result is not None else "Not used"}

RAG Result:
{rag_result if rag_result is not None else "Not used"}

Final Answer:"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )

    track_tokens(response, "Final-Formatter")

    return response.choices[0].message.content.strip()





def agent(user_input, session_id=None):

    if not session_id:
        session_id = "local_standalone_run"

    # Create session log folder
    os.makedirs("logs/sessions", exist_ok=True)

    session_file = f"logs/sessions/session_{session_id}.json"

    # Load existing session or create a new one
    if os.path.exists(session_file):
        with open(session_file, "r", encoding="utf-8") as f:
            session_data = json.load(f)
    else:
        session_data = {
            "session_id": session_id,
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "total_turns": 0,
            "token_usage": {
                "input": 0,
                "output": 0,
                "total": 0
            },
            "turns": []
        }

    # Retrieve history belonging to this session
    conversation_history = session_data["turns"]

    # Capture token snapshots
    start_input = session_tokens["input"]
    start_output = session_tokens["output"]

    original_question = user_input
    question = user_input

    # Step 1: Resolve references BEFORE routing
    question = resolve_context_with_memory(
        question,
        conversation_history
    )

    print("[Orchestrator] Resolved Question:", question)

    # Step 1: Classify user question
    decision = route_question_llm(question)
    print("[Orchestrator] Route:", decision)

    # Step 2: Execute simple routes later
    if decision == "SQL":
     sql_result = sql_tool(question)

     print("[Orchestrator] SQL Result:", sql_result)

     if "Agent Error" in str(sql_result):
        answer = sql_result
     else:
        answer = format_final_answer(question, sql_result=sql_result)
        

    elif decision == "RAG":
      answer = rag_tool(question)
      print("[Orchestrator] RAG Result:", answer)
     

    elif decision == "BOTH":
        plan = plan_tasks(question, decision)
        print("[Orchestrator] Task Plan:", plan)
         # Execute only independent tasks for now
        tasks = plan["tasks"]

        sql_result = None
        rag_result = None

        if all(task["depends_on"] is None for task in tasks):

             for task in tasks:

                 print("\n[Orchestrator] Running:", task["tool"])

                 if task["tool"] == "SQL":
                    sql_result = sql_tool(task["question"])
                    print("[Orchestrator] SQL Result:", sql_result)

                 elif task["tool"] == "RAG":
                    rag_result = rag_tool(task["question"])
                    print("[Orchestrator] RAG Result:", rag_result)

                 # Format one combined answer

             if "Agent Error" in str(sql_result):
                   answer = (
                 "I couldn't retrieve the nutritional information "
                 "needed to complete your request."
            )
             elif sql_result is None or rag_result is None:
                 answer = (
                 "I couldn't retrieve all the information "
                 "needed to complete your request."
                 )
             else:
                 answer = format_final_answer(
                 question,
                 sql_result=sql_result,
                 rag_result=rag_result
               )
        

        else:
            # First experiment: dependent SQL -> RAG only

            if (
                len(tasks) == 2
                and tasks[0]["tool"] == "SQL"
                and tasks[1]["tool"] == "RAG"
                and tasks[0]["depends_on"] is None
                and tasks[1]["depends_on"] == 1
            ):

                print("\n[Orchestrator] Running dependent SQL -> RAG")

                # Step 1: Use the actual task planner question
                sql_question = tasks[0]["question"]
                
                sql_question += (
                 ". Include menu_item in the result. "
                 "Return only the matching items requested."
                )
                rag_task = tasks[1]["question"].lower()

                if "higher" in rag_task:
                    sql_question += (
                    " Sort the results by the requested nutrition metric "
                    "in descending order."
                    )

                elif "lower" in rag_task:
                    sql_question += (
                    " Sort the results by the requested nutrition metric "
                    "in ascending order."
                    )

                sql_result = sql_tool(sql_question)

                print("[Orchestrator] SQL Result:", sql_result)

                  # Step 2: Extract menu_item values from SQL output

                menu_items = []

                if "Agent Error" not in str(sql_result):
                    lines = str(sql_result).strip().splitlines()

                    if lines and "menu_item" in lines[0]:

                       # Split columns using two or more spaces
                

                        headers = re.split(r"\s{2,}", lines[0].strip())
                        if "menu_item" in headers:

                            menu_index = headers.index("menu_item")

                            for line in lines[1:]:

                                values = re.split(r"\s{2,}", line.strip())

                                if len(values) == len(headers):
                                  menu_item = values[menu_index]
                                  menu_items.append(menu_item)

                                # Step 3: Execute RAG for identified menu items
                if not menu_items:
                               print("[Orchestrator] No valid menu items found")
                               answer = "I couldn't identify a matching menu item."

                else:
                    menu_items = menu_items[:1]
                    print("[DEBUG] Menu items:", menu_items)
                                

                    for menu_item in menu_items:

                                 rag_question = (
                                 f"Describe the ingredients of {menu_item} only. "
                                 "Use its product description from the supplied context. "
                                 "Do not answer nutrition or comparison questions."
                            
                                 )

                                 rag_result = rag_tool(rag_question)

                                 rag_result = (
                                  f"Product: {menu_item}\n"
                                  f"Description: {rag_result}"
                                 )

                                 print("[Orchestrator] RAG Result:", rag_result)
                                   
                    # Generate one final answer
                    
                    answer = format_final_answer(
                           question,
                           sql_result=sql_result,
                           rag_result=rag_result
                          )
                                
                                
             # experiment: dependent RAG -> SQL only                    
            elif(
              len(tasks) == 2
             and tasks[0]["tool"] == "RAG"
             and tasks[1]["tool"] == "SQL"
             and tasks[0]["depends_on"] is None
             and tasks[1]["depends_on"] == 1
             ):

             print("\n[Orchestrator] Running dependent RAG -> SQL")

              # Step 1: Identify the product using RAG
             rag_question = (
                tasks[0]["question"]
                + ". Identify the matching product name only. "
                "Do not invent a product."
                )

             rag_result = rag_tool(rag_question)
             rag_result = " ".join(rag_result.split())

             print("[Orchestrator] RAG Identified:", rag_result)

                # Step 2: Pass the result to SQL
             if (
                not rag_result
                or "unavailable" in rag_result.lower()
                or "don't know" in rag_result.lower()
             ):
                print("[Orchestrator] Product not identified")
                answer = "I couldn't identify a matching product."

             else:
                sql_question = (
                    f"Original question: {question}\n"
                    f"SQL task: {tasks[1]['question']}\n"
                    f"Product identified by RAG: {rag_result}\n"
                    "Use the identified product to find its matching "
                    "menu_item in the database. "
                    "Return only the requested nutritional information."
                  )

                sql_result = sql_tool(sql_question)

                print("\n[Orchestrator] Combined Result:")
                print("[Orchestrator] SQL Result:", sql_result)

                # Format once after both tools finish
             if "Agent Error" in str(sql_result):
                answer = sql_result
             else:
                answer = format_final_answer(
                question,
                sql_result=sql_result,
                rag_result=rag_result
            )

    elif decision == "CLARIFY":
         answer = (
        "Could you clarify which McDonald's menu item "
        "or nutritional information you're asking about?"
        )

         print("[Orchestrator] Answer:", answer)
    
    elif decision == "OUT_OF_SCOPE":
        answer = (
        "I can help with McDonald's India menu items, "
        "nutrition and product descriptions. "
        "That information isn't available in my dataset."
        )

        print("[Orchestrator] Answer:", answer)


    else:
        
        answer = (
        "I couldn't determine how to process your question. "
        "Please try rephrasing it."
    )

    print("[Orchestrator] Answer:", answer)

    

    # Calculate token usage for this turn
    current_turn_input = session_tokens["input"] - start_input
    current_turn_output = session_tokens["output"] - start_output

    turn_tokens = {
        "input": current_turn_input,
        "output": current_turn_output,
        "total": current_turn_input + current_turn_output
    }

    # Create the current turn record
    new_turn = {
        "turn_number": len(conversation_history) + 1,
        "timestamp": datetime.now().isoformat(),
        "original_question": original_question,
        "resolved_question": question,
        "routing_decision": decision,
        "answer": answer,
        "tokens_used": turn_tokens
    }

    # Save the turn in conversation history
    conversation_history.append(new_turn)

    # Update session totals
    session_data["total_turns"] = len(conversation_history)

    session_data["token_usage"]["input"] += current_turn_input
    session_data["token_usage"]["output"] += current_turn_output
    session_data["token_usage"]["total"] += turn_tokens["total"]

    session_data["end_time"] = datetime.now().isoformat()

    # Save session data to JSON
    with open(session_file, "w", encoding="utf-8") as f:
        json.dump(session_data, f, indent=4, ensure_ascii=False)

    return answer

   