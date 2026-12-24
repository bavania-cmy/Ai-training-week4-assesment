import warnings
warnings.filterwarnings("ignore")

import torch
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM, AutoModelForSeq2SeqLM

def demo_encoder_only():
    print("\n[1] ENCODER-ONLY ARCHITECTURE (distilbert-base-uncased)")
    print("Use Case: Embeddings, semantic search, classification (bidirectional context)")
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    text = "Transformer encoders read the entire sentence simultaneously."
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)

    # Shape: (batch_size, seq_len, hidden_size)
    last_hidden_state = outputs.last_hidden_state
    cls_embedding = last_hidden_state[:, 0, :]
    print(f"Input Text      : {text}")
    print(f"Token Count     : {inputs['input_ids'].shape[1]}")
    print(f"Hidden State    : {tuple(last_hidden_state.shape)} | [CLS] Vector Norm: {torch.norm(cls_embedding):.4f}")

def demo_decoder_only():
    print("\n[2] DECODER-ONLY ARCHITECTURE (gpt2)")
    print("Use Case: Text generation, chat, code completion (causal left-to-right attention)")
    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    prompt = "In modern AI systems, attention mechanisms allow models to"
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    print(f"Prompt          : {prompt}")
    print(f"Continuation    : {generated_text}")

def demo_encoder_decoder():
    print("\n[3] ENCODER-DECODER ARCHITECTURE (t5-small)")
    print("Use Case: Translation, summarization, structured seq2seq transformation")
    model_name = "t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    article = (
        "summarize: The Transformer architecture replaced recurrent neural networks by relying "
        "entirely on self-attention mechanisms. This design allows massive parallelization during "
        "training and captures long-range dependencies across documents much more effectively."
    )
    inputs = tokenizer(article, return_tensors="pt", max_length=512, truncation=True)
    with torch.no_grad():
        summary_ids = model.generate(**inputs, max_new_tokens=30, min_length=10, num_beams=2)

    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    print(f"Input           : {article}")
    print(f"Seq2Seq Summary : {summary}")

if __name__ == "__main__":
    print("=" * 75)
    print("TASK 3B: HUGGING FACE TRANSFORMER ARCHITECTURES COMPARISON")
    print("=" * 75)
    demo_encoder_only()
    demo_decoder_only()
    demo_encoder_decoder()
    print("\n" + "=" * 75)