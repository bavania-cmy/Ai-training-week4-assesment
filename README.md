# Ai-training-week4-assesment
Overview & Scenario
​A company wants to evaluate what Large Language Models (LLMs) can and cannot do before building production products. This project covers a 1-day hands-on assessment to:
​1. Measure token counts, context windows, and operational costs.
​2. Test LLM capabilities, limitations, hallucinations, and reasoning errors.
​3. Implement core Transformer concepts (self-attention, multi-head attention, positional encoding) from scratch in NumPy.
​4. Build a measured prompt engineering toolkit for support ticket classification and structured JSON extraction.
week4-llm-fundamentals/
├── README.md
├── .env.example              # Template for API keys (NEVER commit .env)
├── requirements.txt          # Python dependencies
├── task1_models_tokens_cost/
│   ├── token_cost_analysis.py
│   └── comparison_and_results.md
├── task2_capabilities_lab/
│   ├── capabilities_lab.py
│   └── results_and_safeguards.md
├── task3_transformer_code/
│   ├── attention_and_pe.py
│   ├── hf_encoder_decoder.py
│   └── positional_encoding.png
└── task4_prompt_toolkit/
    ├── data/
    │   ├── golden_tickets.json
    │   └── resumes.json
    ├── prompts/
    │   ├── v1_basic.txt
    │   ├── v2_structured.txt
    │   └── v3_few_shot.txt
    ├── run_evaluation.py
    └── structured_extraction.py
    
Task 1: Models, Tokens and Cost
​Concepts: Foundation models, tokens, context windows, token pricing.
​[ ] Create a comparison table of GPT, Claude, Llama, and Gemini families (owner, open/closed weights, context window, strengths) citing official sources.
​[ ] Use tiktoken to count tokens for 5 texts (sentence, paragraph, page, JSON, and a Tamil/Hindi sentence) and calculate words per token.
​[ ] Implement estimate_cost(input_tokens, output_tokens, price_in, price_out) (per 1M tokens) and calculate monthly cost for 1,000 chats/day (1,500 input / 400 output tokens).
​[ ] Determine which texts fit in an 8k vs. 128k context window.
​[ ] Recommend one model for a public customer-support bot and one for a private on-premise tool (5-line justification each).
​Task 2: Capabilities and Limitations Lab
​Concepts: LLM capabilities, hallucination, knowledge cutoff, context limits, reasoning errors.
​[ ] Run 1 prompt each for: summarization, classification, extraction, translation, and code generation (rate 1–5).
​[ ] Test knowledge cutoff using a recent event.
​[ ] Test hallucination with a fabricated paper/person, then compare results after adding "say I don't know if unsure".
​[ ] Test context length ("needle in a haystack") by placing a fact in the middle of a long text.
​[ ] Test a multi-step arithmetic problem and logic puzzle, verify by hand, and list 5 safeguards for business applications.
​Task 3: Transformer Concepts in Code
​Concepts: Self-attention, multi-head attention, positional encoding, encoder vs. decoder.
​[ ] Implement single-head self-attention in NumPy (Q, K, V, \frac{Q K^T}{\sqrt{d}}, row-wise softmax). Print the 4 \times 4 attention matrix and verify each row sums to 1.0.
​[ ] Extend to 2-head self-attention, concatenate heads, and apply an output projection.
​[ ] Implement sinusoidal positional encoding (10 positions, 8 dimensions) and plot it.
​[ ] Demonstrate Hugging Face fill-mask (BERT) and text-generation (GPT-2).
​[ ] Write 6 lines explaining encoder-only vs. decoder-only models and why Transformers replaced RNNs.
​Task 4: Prompt Engineering Toolkit
​Concepts: System prompts, zero/few-shot, chain-of-thought, sampling, structured output.
​[ ] Create a golden dataset: 15 support tickets (Billing / Technical / Account + priority) and 5 resume paragraphs with expected JSON.
​[ ] Store 3 prompt versions (v1 basic, v2 Role/Task/Constraints/Output format, v3 3-shot) as files and measure accuracy on the golden set at temperature=0.
​[ ] Compare Chain-of-Thought on 5 word problems with and without "think step by step".
​[ ] Run a creative prompt 5 times at temperature 0, 0.7, and 1.2, and compare top-p 0.3 vs 0.95.
​[ ] Extract {name, skills[], years_experience} from the 5 resumes with and without JSON mode, validate using Pydantic, and count invalid outputs.
​[ ] Rewrite 3 deliberately bad prompts and document the improvements.
