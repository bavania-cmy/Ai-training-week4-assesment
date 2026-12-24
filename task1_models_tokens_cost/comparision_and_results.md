# Task 1: Model Selection, Tokenization & Cost Analysis

## 1. Tokenization Findings Across Data Formats
Running `token_cost_analysis.py` demonstrates that token efficiency varies sharply depending on 
formatting and character density:

| Text Type | Characters | Words | Tiktoken (`cl100k_base`) | Gemini Tokenizer | Chars / Token |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **English Prose** | 183 | 27 | 31 | 32 | ~5.72 |
| **Python Code** | 194 | 23 | 49 | 51 | ~3.80 |
| **Structured JSON** | 146 | 11 | 44 | 46 | ~3.17 |
| **Numbers & Symbols** | 85 | 10 | 38 | 39 | ~2.18 |

### Key Takeaways
* **Standard English Prose** averages roughly **4 to 5.5 characters per token** (~0.75 words per 
token).
* **JSON and Code Overhead:** Punctuation (`{`, `}`, `:`, `"`, indentation spaces) splits into 
individual tokens, increasing token usage by **40%–70%** compared to plain text of the same length.
* **Numbers & Hashes:** Multi-digit numbers and hexadecimal strings break into 1–3 digit chunks, 
resulting in the lowest character-to-token ratio (~2.2 chars/token).

---

## 2. Model Capability & Cost Comparison
For a simulated production workload (**5,000 requests/day** = **150,000 requests/month**, 
averaging **1,200 input tokens** and **300 output tokens** per request = 180M input tokens + 45M 
output tokens/month):

| Model | Context Window | Input Rate (/1M) | Output Rate (/1M) | Monthly Input Cost | Monthly 
Output Cost | Est. Monthly Total | Best Use Case |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **gemini-2.5-flash-lite** | 1M | $0.075 | $0.30 | $13.50 | $13.50 | **$27.00** | High-volume 
classification, routing, simple extraction |
| **gemini-2.5-flash** | 1M | $0.15 | $0.60 | $27.00 | $27.00 | **$54.00** | Balanced speed, tool 
calling, structured JSON extraction |
| **gpt-4o-mini** | 128K | $0.15 | $0.60 | $27.00 | $27.00 | **$54.00** | Lightweight general 
tasks with smaller context needs |
| **gemini-2.5-pro** | 2M | $1.25 | $5.00 | $225.00 | $225.00 | **$450.00** | Complex multi-step 
reasoning, large codebase analysis |
| **gpt-4o** | 128K | $2.50 | $10.00 | $450.00 | $450.00 | **$900.00** | High-stakes synthesis 
where cost is secondary |

---

## 3. Production Cost-Optimization Recommendations
1. **Model Routing (Tiered Architecture):** Route 85–90% of routine extraction and classification 
tasks to `gemini-2.5-flash-lite` ($27/mo) and escalate only ambiguous or multi-step edge cases to 
`gemini-2.5-pro` ($450/mo), cutting spend by **>80%**.
2. **Minify Input Payloads:** Strip unnecessary whitespace and pretty-printed indentation from 
JSON inputs before sending them to the LLM to save 15–25% on input tokens.
3. **Constrain Output Verbosity:** Enforce strict JSON schemas (`response_mime_type="application/
json"`) and concise keys so output tokens—which cost **4x more** than input tokens—stay minimal.
4. **Prompt Caching:** Cache static system instructions and few-shot examples when processing 
repetitive document batches.
