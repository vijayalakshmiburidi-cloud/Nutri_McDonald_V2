# tools/sql_engine.py
import pandas as pd
from config.settings import engine, groq_client, track_tokens
from functools import lru_cache
import sqlglot
from sqlglot import exp
import json
import re

# Supported nutrition terms and their database columns
NUTRITION_METRICS = {
    "calories": "energy_kcal",
    "calorie content": "energy_kcal",
    "energy": "energy_kcal",
    "protein": "protein_g",
    "fat": "total_fat_g",
    "total fat": "total_fat_g",
    "saturated fat": "sat_fat_g",
    "trans fat": "trans_fat_g",
    "cholesterol": "cholesterols_mg",
    "carbs": "total_carbs_g",
    "carbohydrates": "total_carbs_g",
    "sugars": "total_sugars_g",
    "total sugars": "total_sugars_g",
    "added sugar": "added_sugars_g",
    "added sugars": "added_sugars_g",
    "sodium": "sodium_mg"
}

def normalize_metric(user_term):
    """Convert a descriptive metric phrase to a supported metric name."""

    if not isinstance(user_term, str):
        return None

    metric = user_term.casefold().strip()

    # Remove punctuation
    metric = re.sub(r"[^a-z0-9\s]", " ", metric)

    # Remove common descriptive words
    metric = re.sub(
        r"^(?:amount|level|quantity)\s+of\s+",
        "",
        metric
    )

    metric = re.sub(
        r"\b(?:content|amount|level|quantity|of)\b",
        " ",
        metric
    )

    # Clean extra spaces
    metric = re.sub(r"\s+", " ", metric).strip()

    # Normalize this singular form
    if metric == "calorie":
        metric = "calories"

    # Accept only metrics already supported by the project
    if metric in NUTRITION_METRICS:
        return metric

    return None


@lru_cache(maxsize=1)
def get_menu_items():
    """Load the available menu items once and reuse them."""

    result = pd.read_sql(
        "SELECT DISTINCT menu_item FROM menu",
        engine
    )

    return result["menu_item"].dropna().tolist()


@lru_cache(maxsize=1)
def get_menu_schema():
    """Load actual menu table columns and data types once."""

    result = pd.read_sql(
        """
        SELECT COLUMN_NAME, DATA_TYPE
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE()
        AND TABLE_NAME = 'menu'
        ORDER BY ORDINAL_POSITION
        """,
        engine
    )

    return dict(zip(result["COLUMN_NAME"], result["DATA_TYPE"]))


@lru_cache(maxsize=1)
def get_menu_categories():
    """Load available menu categories once and reuse them."""

    result = pd.read_sql(
        "SELECT DISTINCT menu_category FROM menu",
        engine
    )

    return result["menu_category"].dropna().tolist()


def validate_request(request_data):
    """Validate the requested operation, product, category and metrics."""

    allowed_operations = [
        "lookup", "list", "count",
        "ranking", "comparison", "aggregation"
    ]

    operation = request_data.get("operation")

    if not isinstance(operation, str):
        return False, "Invalid operation."

    operation = operation.casefold()

    if operation not in allowed_operations:
        return False, f"Unsupported operation: {operation}"

    # Check requested nutrition metrics
    requested_metrics = request_data.get("requested_metrics", [])

    if not isinstance(requested_metrics, list):
        return False, "Invalid requested metrics."

    
    # Check operation-specific requirements
    product = request_data.get("product_requested")
    products = request_data.get("products_requested", [])

    if not isinstance(products, list):
        return False, "Invalid products list."

    if operation == "lookup" and not product:
        return False, "Lookup requires a product."

    if operation == "ranking" and not requested_metrics:
        return False, "Ranking requires a nutrition metric."

    if operation == "aggregation" and not requested_metrics:
        return False, "Aggregation requires a nutrition metric."

    comparison_products = list(products)

    if product:
       comparison_products.append(product)

    if operation == "comparison" and len(comparison_products) < 2:
       return False, "Comparison requires at least two products."


    actual_columns = get_menu_schema()

    for metric in requested_metrics:

        if not isinstance(metric, dict):
            return False, "Invalid metric information."

        user_term = metric.get("user_term")
        column = metric.get("column")

        if not isinstance(user_term, str) or not isinstance(column, str):
            return False, "Unsupported nutritional metric."

        normalized_term = normalize_metric(user_term)

        if normalized_term is None:
          return False, f"Unsupported nutritional metric: {user_term}"

        expected_column = NUTRITION_METRICS[normalized_term]

        if column != expected_column:
            return False, f"Incorrect column mapping for: {user_term}"

        if column not in actual_columns:
            return False, f"Column not found in database: {column}"

    
    # Check requested product names
    requested_products = []

    if product is not None:
        requested_products.append(product)

    requested_products.extend(products)

    if requested_products:
        available_items = {
            item.casefold() for item in get_menu_items()
        }

        for item in requested_products:

            if not isinstance(item, str) or not item.strip():
                return False, "Invalid product name."

            if item.casefold() not in available_items:
                return False, f"Product not found: {item}"


    # Check requested category
    category = request_data.get("category_requested")

    if category is not None:

        if not isinstance(category, str) or not category.strip():
            return False, "Invalid category."

        available_categories = [
            item.casefold() for item in get_menu_categories()
        ]

        if category.casefold() not in available_categories:
            return False, f"Category not found: {category}"

    return True, "Request validation passed."

def validate_generated_sql(sql, request_data):
    """Validate SQL syntax, table names and column names."""

    if not isinstance(sql, str) or not sql.strip():
        return False, "SQL query is empty."

    try:
        statements = sqlglot.parse(sql, read="mysql")

    except sqlglot.errors.ParseError:
        return False, "Invalid MySQL SQL syntax."

    if len(statements) != 1:
        return False, "Only one SQL statement is allowed."

    query = statements[0]

    if not isinstance(query, exp.Select):
        return False, "Only SELECT statements are allowed."

    # Check that the query uses the menu table
    tables = list(query.find_all(exp.Table))

    if not tables:
        return False, "Query must use the menu table."

    for table in tables:

        if table.name.casefold() != "menu":
            return False, f"Unsupported table: {table.name}"

        if table.db or table.catalog:
            return False, "Database-qualified tables are not allowed."

    # Check columns against the actual database schema
    actual_columns = {
        column.casefold() for column in get_menu_schema()
    }

    # Allow aliases used in the SELECT clause
    selected_aliases = {
        projection.alias.casefold()
        for projection in query.expressions
        if projection.alias
    }

    for column in query.find_all(exp.Column):

        column_name = column.name.casefold()

        if column_name == "*":
            continue

        if (
            column_name not in actual_columns
            and column_name not in selected_aliases
        ):
            return False, f"Unsupported column: {column.name}"

    # Check that SQL uses the requested product names
        requested_products = []

    product = request_data.get("product_requested")
    products = request_data.get("products_requested", [])

    if product:
        requested_products.append(product)

    requested_products.extend(products)

    if requested_products:

        sql_products = set()
        where_clause = query.args.get("where")

        if where_clause:

            for condition in where_clause.find_all(exp.EQ):

                left = condition.this
                right = condition.expression

                if (
                    isinstance(left, exp.Column)
                    and left.name.casefold() == "menu_item"
                    and isinstance(right, exp.Literal)
                    and right.is_string
                ):
                    sql_products.add(right.this.casefold())

                elif (
                    isinstance(right, exp.Column)
                    and right.name.casefold() == "menu_item"
                    and isinstance(left, exp.Literal)
                    and left.is_string
                ):
                    sql_products.add(left.this.casefold())

            for condition in where_clause.find_all(exp.In):

                if (
                    isinstance(condition.this, exp.Column)
                    and condition.this.name.casefold() == "menu_item"
                ):
                    for value in condition.expressions:

                        if isinstance(value, exp.Literal) and value.is_string:
                            sql_products.add(value.this.casefold())

                        # Check that every OR branch restricts the requested product
            for condition in where_clause.find_all(exp.Or):

                for branch in [condition.this, condition.expression]:

                    branch_has_product = False

                    for product_condition in branch.find_all(exp.EQ):

                        left = product_condition.this
                        right = product_condition.expression

                        if (
                            isinstance(left, exp.Column)
                            and left.name.casefold() == "menu_item"
                            and isinstance(right, exp.Literal)
                            and right.is_string
                        ):
                            branch_has_product = True

                        elif (
                            isinstance(right, exp.Column)
                            and right.name.casefold() == "menu_item"
                            and isinstance(left, exp.Literal)
                            and left.is_string
                        ):
                            branch_has_product = True

                    for product_condition in branch.find_all(exp.In):

                        if (
                            isinstance(product_condition.this, exp.Column)
                            and product_condition.this.name.casefold() == "menu_item"
                        ):
                            branch_has_product = True

                    if not branch_has_product:
                        return False, "OR condition can bypass the requested product filter."

        requested_product_names = {
            item.strip().casefold()
            for item in requested_products
        }

        if sql_products != requested_product_names:
            return False, "SQL product filters do not match requested products."

    # Check that SQL selects the requested nutrition metrics
    selected_columns = {
        column.name.casefold()
        for projection in query.expressions
        for column in projection.find_all(exp.Column)
    }

    requested_metrics = request_data.get("requested_metrics", [])

    for metric in requested_metrics:

        metric_column = metric.get("column")

        if (
            metric_column
            and metric_column.casefold() not in selected_columns
        ):
            return False, (
                f"SQL does not select requested metric: {metric_column}"
            )
        
    # Check that SQL uses the requested menu category
    category = request_data.get("category_requested")

    if category:
        category_found = False
        where_clause = query.args.get("where")

        if where_clause:

            for condition in where_clause.walk():

                if not isinstance(condition, (exp.EQ, exp.Like)):
                    continue

                left = condition.this
                right = condition.expression

                if (
                    isinstance(left, exp.Column)
                    and left.name.casefold() == "menu_category"
                    and isinstance(right, exp.Literal)
                    and right.is_string
                ):

                    if isinstance(condition, exp.EQ):
                        matches_category = (
                            right.this.casefold() == category.casefold()
                        )
                    else:
                        matches_category = (
                            category.casefold() in right.this.casefold()
                        )

                    if matches_category:

                        # A category filter inside OR is not mandatory
                        parent = condition.parent
                        inside_or = False

                        while parent is not None and not isinstance(parent, exp.Where):

                            if isinstance(parent, exp.Or):
                                inside_or = True
                                break

                            parent = parent.parent

                        if not inside_or:
                            category_found = True

        if not category_found:
            return False, f"SQL does not filter for requested category: {category}"

    return True, "SQL validation passed."



def sql_tool(question):
    """
    Generates, validates and executes a MySQL query.
    Includes a 3-attempt self-healing loop.
    """

    schema = ", ".join(
        f"{column} ({data_type})"
        for column, data_type in get_menu_schema().items()
    )

    categories = get_menu_categories()

    messages = [{
        "role": "user",
        "content": f"""
You generate MySQL queries for the Nutri_McDonald database.

Table: menu({schema})

Available categories: {categories}

Supported nutrition metric mappings:
{NUTRITION_METRICS}


Return one valid JSON object using this structure:

{{
    "operation": "lookup",
    "requested_metrics": [],
    "product_requested": null,
    "products_requested": [],
    "category_requested": null,
    "filters": [],
    "sort": null,
    "sql": "SELECT ..."
}}

Rules:

1. Classify the question as lookup, list, count, ranking,
   comparison or aggregation. Use "unsupported" if none applies.

2. Map requested nutrition terms using the supplied metric mappings.
   requested_metrics must always be a list of dictionaries.
   Every dictionary must contain user_term and column.
   Never return a metric as a plain string.
   Use an empty list only when no nutrition metric is requested.
   
3. Return exact product names in product_requested or
   products_requested. Never invent or substitute products.

   When an exact product name is identified, use = in SQL.
   Use LIKE only for broad text searches when no exact
   product name is identified.

4. Return the exact available category in category_requested,
   or null when no category is requested.

5. Preserve requested filters and sorting in the JSON.
   Use actual database columns only.

6. Generate one read-only MySQL SELECT query using only
   the menu table. Preserve all requested conditions.
   For LIKE text matching, use %% on both sides,
   for example LIKE '%%burger%%', not '%burger%'.

7. Use appropriate SQL operations:
   COUNT for counts, AVG/MIN/MAX/SUM for aggregations,
   ORDER BY and LIMIT 5 for rankings,
   and LIMIT 10 for general lists.

8. Always return all JSON fields, even when their values
   are null or empty. For unsupported requests, return
   operation as "unsupported" and sql as null.
   Return JSON only, without markdown or code fences.

Question: {question}
"""
    }]

    original_request_data = None

    for attempt in range(1, 4):

        print(f"[SQL] Attempt {attempt}/3...")

        response = groq_client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=messages,
            temperature=0,
        )

        track_tokens(response, "SQL")

        response_text = (
            response.choices[0].message.content or ""
        ).strip()

        # Remove code fences if Groq adds them
        if response_text.startswith("```"):
            response_text = (
                response_text
                .replace("```json", "", 1)
                .replace("```", "")
                .strip()
            )

        # Read Groq's structured JSON response
        try:
            response_data = json.loads(response_text)

        except json.JSONDecodeError:
            return "Agent Error: Invalid structured response from Groq."

        if not isinstance(response_data, dict):
            return "Agent Error: Expected a JSON object from Groq."

        
        # Preserve the original validated request during retries
        if original_request_data is None:

            request_data = response_data

            print("[SQL] Generated request:", request_data)

            # Step 1: Validate the user's original request
            valid, message = validate_request(request_data)

            if not valid:
                print(f"[SQL] Request rejected: {message}")
                return f"Agent Error: {message}"

            original_request_data = request_data.copy()

        else:

            # Keep original requirements and accept only new SQL
            request_data = original_request_data.copy()
            request_data["sql"] = response_data.get("sql")

            print("[SQL] Retry SQL received:", request_data.get("sql"))

        # Step 2: Validate generated SQL against original requirements
        sql = request_data.get("sql")

        valid, message = validate_generated_sql(sql, request_data)


    
        if not valid:
            print(f"[SQL] SQL validation failed: {message}")

            if attempt == 3:
                return f"Agent Error: SQL validation failed: {message}"

            messages.append({
                "role": "assistant",
                "content": response_text
            })

            messages.append({
                "role": "user",
                "content": (
                    f"SQL validation failed: {message} "
                    "Correct the SQL and return the same JSON structure. "
                    "Preserve the original operation, product, category "
                    "and requested nutrition metrics. "
                    "Do not change the user's requirements."
                )
            })

            continue

        print(f"[SQL] Validated SQL: {sql}")

        # Step 3: Execute only validated SQL
        try:
            result = pd.read_sql(sql.strip().rstrip(";"), engine)

            if result.empty:
                return "No matching records found for the requested conditions."

            print(f"[SQL] Success on attempt {attempt}!")

            return result.to_string(index=False)

        except Exception as e:

            print(f"[SQL] Execution error: {e}")

            if attempt == 3:
                break

            messages.append({
                "role": "assistant",
                "content": response_text
            })

            messages.append({
                "role": "user",
                "content": (
                    f"MySQL execution error: {e}\n"
                    "Correct the SQL and return the same JSON structure. "
                    "Preserve the original operation, product, category, "
                    "nutrition metric and all user conditions. "
                    "Do not remove filters or substitute products."
                )
            })

    return "Agent Error: SQL failed after 3 attempts."