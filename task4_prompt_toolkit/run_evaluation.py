import json
import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL_ID = "gemini-3.5-flash-lite"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not found in .env")
    return genai.Client(api_key=api_key)

def generate(client, prompt: str, temperature: float = 0.0, top_p: float = 0.95) -> str:
    resp = client.models.generate_content(
        model=MODEL_ID,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature, top_p=top_p),
    )
    time.sleep(4)  # Respect free-tier RPM limits
    return resp.text.strip()

# -------------------------------------------------------------------------
# PART 1: 3 Prompt Versions on 15 Golden Tickets (Temperature = 0)
# -------------------------------------------------------------------------
def run_golden_set_eval(client):
    print("\n" + "=" * 75)
    print("PART 1: PROMPT ITERATION ACCURACY ON GOLDEN SET (15 TICKETS, TEMP=0)")
    print("=" * 75)

    with open(os.path.join(BASE_DIR, "data", "golden_tickets.json"), "r", encoding="utf-8") as f:
        tickets = json.load(f)

    results_summary = []
    for label, fname in [("v1", "v1_basic.txt"), ("v2", "v2_structured.txt"), ("v3", "v3_few_shot.txt")]:
        with open(os.path.join(BASE_DIR, "prompts", fname), "r", encoding="utf-8") as f:
            template = f.read()

        correct = 0
        for item in tickets:
            pred = generate(client, template.format(ticket_text=item["text"]), temperature=0.0)
            # Match exact single-word category for clean scoring
            if pred.strip().lower() == item["category"].lower():
                correct += 1

        pct = round((correct / len(tickets)) * 100)
        results_summary.append(f"{label}: {correct}/{len(tickets)} ({pct}%)")

    print(" | ".join(results_summary))

# -------------------------------------------------------------------------
# PART 2: Chain-of-Thought on 5 Word Problems
# -------------------------------------------------------------------------
WORD_PROBLEMS = [
    {"q": "A bakery makes 48 muffins. They sell 3/4 in the morning and half of the remainder in the afternoon. How many muffins are left?", "ans": "6"},
    {"q": "A train travels 120 km in 1.5 hours, stops for 30 minutes, then travels 180 km in 2 hours. What is its average speed for the entire trip in km/h?", "ans": "75"},
    {"q": "Ravi has 3 times as many marbles as Sam. After Ravi gives 14 marbles to Sam, they have equal marbles. How many marbles did Ravi start with?", "ans": "42"},
    {"q": "A store discounts a $80 jacket by 25%, then applies an extra 10% loyalty discount on the sale price. What is the final price in dollars?", "ans": "54"},
    {"q": "If 5 machines take 5 minutes to make 5 widgets, how many minutes do 100 machines take to make 100 widgets?", "ans": "5"},
]

def check_numeric_answer(text: str, expected: str) -> bool:
    numbers = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    return bool(numbers) and numbers[-1] == expected

def run_cot_experiment(client):
    print("\n" + "=" * 75)
    print("PART 2: CHAIN-OF-THOUGHT ON 5 WORD PROBLEMS")
    print("=" * 75)

    direct_correct = 0
    cot_correct = 0

    for wp in WORD_PROBLEMS:
        ans_direct = generate(client, f"Answer with only the final number.\nProblem: {wp['q']}", temperature=0.0)
        if check_numeric_answer(ans_direct, wp["ans"]):
            direct_correct += 1

        ans_cot = generate(client, f"{wp['q']}\nLet's think step by step, then state the final number on the last line.", temperature=0.0)
        if check_numeric_answer(ans_cot, wp["ans"]):
            cot_correct += 1

    print(f"Without CoT: {direct_correct}/5 | With 'think step by step': {cot_correct}/5")

# -------------------------------------------------------------------------
# PART 3: Sampling Parameters (Temperature 0, 0.7, 1.2 & Top-P 0.3 vs 0.95)
# -------------------------------------------------------------------------
def run_sampling_experiment(client):
    print("\n" + "=" * 75)
    print("PART 3: SAMPLING PARAMETERS (TEMPERATURE & TOP-P)")
    print("=" * 75)

    creative_prompt = "Write a one-sentence tagline for a coffee shop on Mars."

    for temp in [0.0, 0.7, 1.2]:
        outputs = [generate(client, creative_prompt, temperature=temp, top_p=0.95) for _ in range(5)]
        unique_count = len(set(outputs))
        print(f"\nTemperature = {temp} (5 runs -> {unique_count}/5 unique outputs):")
        for i, out in enumerate(outputs, 1):
            print(f"  Run {i}: {out}")

    print("\n--- Comparing Top-P at Temperature = 1.0 ---")
    for top_p in [0.3, 0.95]:
        outputs = [generate(client, creative_prompt, temperature=1.0, top_p=top_p) for _ in range(3)]
        print(f"\nTop-P = {top_p} (3 runs -> {len(set(outputs))}/3 unique):")
        for i, out in enumerate(outputs, 1):
            print(f"  Run {i}: {out}")

if __name__ == "__main__":
    client = get_client()
    run_golden_set_eval(client)
    run_cot_experiment(client)
    run_sampling_experiment(client)



