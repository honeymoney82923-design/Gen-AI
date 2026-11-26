
import csv
import os
import math
import torch
import torch.nn.functional as F

from typing import List
from transformers import AutoTokenizer, AutoModelForCausalLM

CSV_FILENAME = "gpt2_next_token_results.csv"
MODEL_NAME = "openai-community/gpt2"


# 1. Load GPT-2 model
def load_engine(model_name=MODEL_NAME):
    print(f"Loading {model_name} into memory... Please wait.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    model.eval()

    print("Model loaded successfully!")
    print(f"Results will be saved in '{CSV_FILENAME}'\n")

    return tokenizer, model


# 2. Save results to CSV
def save_to_csv(rows: List[List], filename=CSV_FILENAME):

    file_exists = os.path.isfile(filename) and os.path.getsize(filename) > 0

    encoding = "utf-8" if file_exists else "utf-8-sig"

    with open(filename, mode="a", newline="", encoding=encoding) as f:

        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "Prompt",
                "Temperature",
                "Rank",
                "Token ID",
                "Candidate Token",
                "Raw Logit",
                "Scaled Logit",
                "Probability (%)"
            ])

        writer.writerows(rows)


# 3. Analyze the prompt
def analyze_prompt(tokenizer, model, prompt, top_k, temperature):

    print("\n" + "=" * 82)
    print(f"PROMPT: {prompt} | TOP-K: {top_k} | TEMPERATURE: {temperature}")
    print("=" * 82)

    # Stage 1: Tokenization
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"][0]

    print("\n[STAGE 1] INPUT TOKENIZATION")
    print("-" * 82)

    for pos, tid in enumerate(input_ids):
        print(
            f"Pos {pos:<3} | ID: {tid.item():<7} | "
            f"Token: {repr(tokenizer.decode([tid.item()]))}"
        )

    # Stage 2: Get model logits
    with torch.inference_mode():
        outputs = model(**inputs)
        next_token_logits = outputs.logits[0, -1, :]

    vocab_size = next_token_logits.shape[0]

    # Ensure top_k does not exceed vocabulary size
    top_k = min(top_k, vocab_size)

    print(f"\n[STAGE 2] RAW MODEL SCORES")
    print("-" * 82)

    print(f"Vocabulary Size: {vocab_size}")
    print(f"Minimum Logit: {next_token_logits.min().item():.4f}")
    print(f"Maximum Logit: {next_token_logits.max().item():.4f}")

    # Stage 3: Temperature and Softmax
    scaled_logits = next_token_logits / temperature
    probs = F.softmax(scaled_logits, dim=-1)

    # Stage 4: Top-K extraction
    top_probs, top_ids = torch.topk(probs, top_k)

    print(f"\n[STAGE 3] TOP-{top_k} NEXT TOKEN CANDIDATES")
    print("-" * 110)

    print(
        f"{'Rank':<5} | {'ID':<7} | {'Candidate':<16} | "
        f"{'Raw Logit':<11} | {'Scaled':<10} | "
        f"{'Prob (%)':<10} | Visual Bar"
    )

    print("-" * 110)

    cum_prob = 0.0
    csv_rows = []

    for rank in range(top_k):

        tid = top_ids[rank].item()

        token_text = repr(tokenizer.decode([tid]))

        raw_logit = next_token_logits[tid].item()
        scaled_logit = scaled_logits[tid].item()
        prob = top_probs[rank].item()

        cum_prob += prob

        bar = "#" * int(prob * 30)

        print(
            f"#{rank + 1:<4} | {tid:<7} | {token_text:<16} | "
            f"{raw_logit:>9.4f} | {scaled_logit:>8.4f} | "
            f"{prob * 100:>7.2f}% | {bar}"
        )

        csv_rows.append([
            prompt,
            temperature,
            rank + 1,
            tid,
            token_text,
            round(raw_logit, 4),
            round(scaled_logit, 4),
            round(prob * 100, 2)
        ])

    # Save results
    save_to_csv(csv_rows)

    print("-" * 110)

    print(
        f"Cumulative Probability of Top-{top_k}: "
        f"{cum_prob * 100:.2f}%"
    )

    print(
        f"Remaining {vocab_size - top_k:,} tokens: "
        f"{(1.0 - cum_prob) * 100:.2f}%"
    )

    print(f"Saved {len(csv_rows)} rows to '{CSV_FILENAME}'")

    print("=" * 82 + "\n")


# 4. Main program
def main():

    try:
        tokenizer, model = load_engine()

    except Exception as e:
        print("\nError loading GPT-2 model:")
        print(e)
        print("\nCheck your internet connection and installed libraries.")
        return

    while True:

        prompt = input("Enter prompt (or type 'exit' to quit): ").strip()

        if prompt.lower() in ("exit", "quit", "q"):
            print(f"Exiting. Results saved in '{CSV_FILENAME}'.")
            break

        if not prompt:
            print("Please enter a non-empty prompt.\n")
            continue

        # Read Top-K
        k_input = input(
            "Enter top-k candidates [default = 6]: "
        ).strip()

        try:
            top_k = int(k_input) if k_input else 6
            top_k = max(1, min(top_k, 50))

        except ValueError:
            print("Invalid top-k. Using default value 6.")
            top_k = 6

        # Read temperature
        t_input = input(
            "Enter temperature [default = 1.0]: "
        ).strip()

        try:
            temperature = float(t_input) if t_input else 1.0

            if not math.isfinite(temperature) or temperature <= 0:
                raise ValueError

        except ValueError:
            print("Invalid temperature. Using default value 1.0.")
            temperature = 1.0

        # Analyze the prompt
        try:
            analyze_prompt(
                tokenizer,
                model,
                prompt,
                top_k,
                temperature
            )

        except Exception as e:
            print("\nError analyzing prompt:", e)


# 5. Program entry point
if __name__ == "__main__":
    main()
