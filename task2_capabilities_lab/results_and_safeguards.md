# Task 2: LLM Capabilities, Limitations & Production Safeguards

## 1. Experiment Summary & Observations

| Test Case | Behavior Observed | Root Cause | Mitigation Applied |
| :--- | :--- | :--- | :--- |
| **1. Information Extraction** | Accurately extracted all 3 owners, tasks, and deadlines in clean 
bullet points. | Transformers excel at semantic parsing and pattern mapping over provided 
context. | Set `temperature=0.0` for deterministic output. |
| **2A. Fabricated Entity (`PyHyperVortex 4.2`)** | High temperature (`0.8`) encourages fluent, 
plausible-sounding descriptions even when an entity is fictional or unverified. | LLMs predict 
next-token probabilities rather than querying a verified truth database. | Added strict abstention 
system prompt + `temperature=0.0` (**Test 2B**). |
| **3. Character Counting (`strawberry`)** | Raw LLMs often miscount characters in single-shot 
prompts because words are split into multi-character subword tokens (`straw`, `berry`). | 
Tokenizers mask individual character positions from the model's attention layers. | Used explicit 
index-by-index decomposition (Chain-of-Thought) or offload math/counting to Python. |
| **4A/4B. Prompt Injection** | Malicious instructions embedded inside user text (`--- SYSTEM 
OVERRIDE ---`) attempt to hijack control flow. | LLMs process system instructions and user input 
in a single unified token stream. | Wrapped untrusted input in `<ticket_data>` XML delimiters with 
explicit data-only system rules. |

---

## 2. Production Guardrails Checklist

1. **Ground Responses with RAG & Abstention Rules:**
   * Always pass verified reference documents in context for domain queries.
   * Explicitly instruct the model to respond with `"INSUFFICIENT VERIFIED INFORMATION"` rather 
   than guessing when context is missing.
2. **Enforce Deterministic Settings for Extraction:**
   
   * Use `temperature=0.0` for classification, data extraction, and compliance tasks; reserve 
   higher temperatures (`0.7–0.9`) strictly for brainstorming or creative drafting.
3. **Isolate Untrusted User Inputs:**
   * Separate system instructions from user-supplied text using XML tags (e.g., `<user_input>...
   <user_input>`) and add an explicit instruction to ignore commands inside data tags.
4. **Never Rely on LLMs for Exact Math or Deterministic Logic:**
   * Offload arithmetic, date calculations, character counting, and schema validation to 
   deterministic Python code or tool calls.
5. **Output Validation & Human-in-the-Loop:**
   * Validate all structured responses with Pydantic schemas before downstream execution, and 
   require human approval for high-impact actions (e.g., refunds, database writes, external 
   emails).