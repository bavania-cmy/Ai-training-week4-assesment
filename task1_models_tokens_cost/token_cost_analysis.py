import os
from dotenv import load_dotenv
from google import genai
import tiktoken

# Load environment variables from .env
load_dotenv()

def get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Warning: GEMINI_API_KEY not found in .env. Live Gemini token counting will be skipped.")
        return None
    return genai.Client(api_key=api_key)

# Sample payloads representing different real-world workloads
SAMPLES = {
    "English Prose": (
        "Large language models process text by breaking it down into subword units called tokens. "
        "Understanding token density is essential for optimizing latency and API costs in production."
    ),
    "Python Code": (
        "def calculate_cost(tokens: int, rate_per_million: float) -> float:\n"
        "    if tokens < 0:\n"
        "        raise ValueError('Token count cannot be negative')\n"
        "    return round((tokens / 1_000_000) * rate_per_million, 6)\n"
    ),
    "Structured JSON": (
        '{"ticket_id": "TCK-9042", "priority": "HIGH", "category": "Billing", '
        '"customer": {"id": 482910, "tier": "Enterprise"}, "resolved": false}'
    ),
    "Numbers & Symbols": (
        "2026-12-24 | INR 1,45,890.50 | USD $1,750.25 | SHA256: 9f86d081884c7d659a2feaa0c55ad015"
    ),
}

# Pricing per 1 Million tokens (USD) for comparison
MODEL_PRICING = {
    "gemini-2.5-flash-lite": {"input": 0.075, "output": 0.30, "context": "1M"},
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60, "context": "1M"},
    "gemini-2.5-pro": {"input": 1.25, "output": 5.00, "context": "2M"},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60, "context": "128K"},
    "gpt-4o": {"input": 2.50, "output": 10.00, "context": "128K"},
}

def analyze_tokenization():
    enc = tiktoken.get_encoding("cl100k_base")
    client = get_gemini_client()

    print("=" * 78)
    print(f"{'Text Type':<20} | {'Chars':<6} | {'Words':<6} | {'Tiktoken':<8} | {'Gemini':<8} | {'Chars/Tok'}")
    print("-" * 78)

    total_gemini_tokens = 0

    for label, text in SAMPLES.items():
        char_count = len(text)
        word_count = len(text.split())
        tiktoken_count = len(enc.encode(text))

        if client:
            try:
                resp = client.models.count_tokens(
                    model="gemini-2.5-flash-lite",
                    contents=text,
                )
                gemini_count = resp.total_tokens
            except Exception:
                gemini_count = tiktoken_count
        else:
            gemini_count = tiktoken_count

        total_gemini_tokens += gemini_count
        ratio = round(char_count / gemini_count, 2) if gemini_count else 0

        print(f"{label:<20} | {char_count:<6} | {word_count:<6} | {tiktoken_count:<8} | {gemini_count:<8} | {ratio}")

    print("=" * 78)
    return total_gemini_tokens

def estimate_monthly_cost(avg_input_tokens: int, avg_output_tokens: int, requests_per_day: int):
    monthly_requests = requests_per_day * 30
    total_in = avg_input_tokens * monthly_requests
    total_out = avg_output_tokens * monthly_requests

    print(f"\nMONTHLY COST PROJECTION ({requests_per_day:,} req/day = {monthly_requests:,} req/month)")
    print(f"Workload: {avg_input_tokens} input tokens + {avg_output_tokens} output tokens per request")
    print("=" * 78)
    print(f"{'Model':<24} | {'Context':<7} | {'Input Cost':<12} | {'Output Cost':<12} | {'Total/Mo'}")
    print("-" * 78)

    for model, rates in MODEL_PRICING.items():
        in_cost = (total_in / 1_000_000) * rates["input"]
        out_cost = (total_out / 1_000_000) * rates["output"]
        total_cost = in_cost + out_cost
        print(
            f"{model:<24} | {rates['context']:<7} | "
            f"${in_cost:<11.2f} | ${out_cost:<11.2f} | ${total_cost:.2f}"
        )
    print("=" * 78)

if __name__ == "__main__":
    analyze_tokenization()
    # Simulate a production customer support / resume parsing workload:
    # 1,200 input tokens (system prompt + document) and 300 output tokens (JSON response) at 5,000 req/day
    estimate_monthly_cost(avg_input_tokens=1200, avg_output_tokens=300, requests_per_day=5000)