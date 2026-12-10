import json
import os
from openai import OpenAI
from dotenv import load_dotenv
import gradio as gr

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)

# ---------- Config ----------

UNITS = ["g", "ml"]

CATEGORIES = ["fresh_protein", "fresh_vegetable",
              "pantry_protein", "pantry_vegetable", "carb"]

AISLE_MAP = {
    "fresh_protein":   "Fresh",
    "fresh_vegetable": "Fresh",
    "pantry_protein":  "Pantry",
    "pantry_vegetable":"Pantry",
    "carb":            "Pantry",
}

# ---------- LLM: dish name -> recipe ----------

def generate_recipe(dish_name: str) -> dict:
    system_prompt = """
You are a recipe assistant. Given a dish name, return a JSON object with exactly these keys:
- "name": string, the dish name in English
- "ingredients": array of objects, each with:
  - "name": string, ingredient name in English lowercase
  - "quantity": number, amount for one serving
  - "unit": string, MUST be "g" for solids or "ml" for liquids. No other units allowed.
  - "category": string, MUST be one of: fresh_protein, fresh_vegetable, pantry_protein, pantry_vegetable, carb

EXAMPLE JSON OUTPUT:
{
  "name": "Tomato and Egg Stir-fry",
  "ingredients": [
    {"name": "tomato", "quantity": 450, "unit": "g", "category": "fresh_vegetable"},
    {"name": "egg", "quantity": 150, "unit": "g", "category": "pantry_protein"}
  ]
}

Return ONLY the JSON object, no other text.
"""

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": dish_name},
        ],
        response_format={"type": "json_object"},
        max_tokens=2000,
    )

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("DeepSeek returned empty content. Retry the request.")

    parsed = json.loads(content)
    return {
        "name": parsed["name"],
        "ingredients": [
            {
                "name": i["name"],
                "quantity": float(i["quantity"]),
                "unit": i["unit"],
                "category": i["category"],
            }
            for i in parsed["ingredients"]
        ],
    }

# ---------- Validation ----------

def validate_recipe(recipe):
    errors = []
    for ing in recipe["ingredients"]:
        if ing["unit"] not in UNITS:
            errors.append(f"{ing['name']}: unit '{ing['unit']}' not in {UNITS}")
        if ing["category"] not in CATEGORIES:
            errors.append(f"{ing['name']}: category '{ing['category']}' not in {CATEGORIES}")
        if ing["quantity"] <= 0:
            errors.append(f"{ing['name']}: quantity must be > 0")
    if errors:
        raise ValueError("Invalid recipe:\n" + "\n".join(errors))
    return recipe

# ---------- Recipe -> template ----------

def recipe_to_template(recipe):
    template = []
    for ing in recipe["ingredients"]:
        template.append({
            "name": ing["name"],
            "quantity": ing["quantity"],
            "unit": ing["unit"],
            "category": ing["category"],
            "source_recipes": [recipe["name"]],
        })
    return template

# ---------- Template - inventory -> shopping list ----------

def generate_shopping_list(curr_inventory, target_template):
    inventory_map = {}
    for item in curr_inventory:
        key = (item["name"], item["unit"])
        inventory_map[key] = inventory_map.get(key, 0) + item["quantity"]

    shopping_list = []
    for target in target_template:
        key = (target["name"], target["unit"])
        current_qty = inventory_map.get(key, 0)
        needed = max(0, target["quantity"] - current_qty)
        shopping_list.append({
            "name": target["name"],
            "current": current_qty,
            "target": target["quantity"],
            "to_buy": needed,
            "unit": target["unit"],
            "category": target["category"],
            "source_recipes": target.get("source_recipes", []),
        })
    return shopping_list

# ---------- Group by aisle ----------

def group_by_aisle(shopping_list):
    grouped = {}
    for item in shopping_list:
        aisle = AISLE_MAP.get(item["category"], "Other")
        grouped.setdefault(aisle, []).append(item)
    return grouped

# ---------- Format ----------

def format_recipe(recipe):
    lines = [f"Dish: {recipe['name']}", "Ingredients:"]
    for ing in recipe["ingredients"]:
        lines.append(f"  - {ing['name']}: {ing['quantity']} {ing['unit']} ({ing['category']})")
    return "\n".join(lines)

def format_shopping_list(grouped):
    lines = []
    for aisle, items in grouped.items():
        lines.append(f"[{aisle}]")
        for item in items:
            if item["to_buy"] > 0:
                lines.append(
                    f"  {item['name']}: buy {item['to_buy']} {item['unit']} "
                    f"(have {item['current']}, need {item['target']})"
                )
            else:
                lines.append(f"  {item['name']}: already have enough")
    return "\n".join(lines)

# ---------- Gradio wrapper ----------

def run_pipeline(dish_name):
    if not dish_name or not dish_name.strip():
        return "Please enter a dish name.", ""

    try:
        recipe = generate_recipe(dish_name)
        validate_recipe(recipe)
        template = recipe_to_template(recipe)
        shopping_list = generate_shopping_list([], template)
        grouped = group_by_aisle(shopping_list)

        return format_recipe(recipe), format_shopping_list(grouped)
    except Exception as e:
        return f"Error: {str(e)}", ""

with gr.Blocks(title="Recipe & Shopping List") as demo:
    gr.Markdown("# Recipe & Shopping List Generator")
    gr.Markdown("Enter a dish name to get its recipe and a shopping list.")

    with gr.Row():
        dish_input = gr.Textbox(
            label="Dish Name",
            placeholder="e.g. spaghetti bolognese",
            scale=3,
        )
        submit_btn = gr.Button("Generate", variant="primary", scale=1)

    with gr.Row():
        recipe_output = gr.Textbox(label="Recipe", lines=12)
        shopping_output = gr.Textbox(label="Shopping List", lines=12)

    submit_btn.click(fn=run_pipeline, inputs=dish_input, outputs=[recipe_output, shopping_output])
    dish_input.submit(fn=run_pipeline, inputs=dish_input, outputs=[recipe_output, shopping_output])

if __name__ == "__main__":
    demo.launch(share=True)