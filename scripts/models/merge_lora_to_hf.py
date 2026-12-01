#!/usr/bin/env python3
"""
merge_lora_to_hf.py — Merge PEFT LoRA adapter into base model and save as full HuggingFace model.
"""

import argparse
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def merge_lora(base_model_path: str, lora_path: str, output_path: str):
    print(f"Loading base model from {base_model_path}...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
    )

    print(f"Loading LoRA adapter from {lora_path}...")
    model = PeftModel.from_pretrained(base_model, lora_path)

    print("Merging weights...")
    merged_model = model.merge_and_unload()

    print(f"Saving merged model to {output_path}...")
    os.makedirs(output_path, exist_ok=True)
    merged_model.save_pretrained(output_path, max_shard_size="4GB")

    print(f"Saving tokenizer to {output_path}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(lora_path, trust_remote_code=True)
    except Exception:
        print(f"LoRA path has no tokenizer; loading tokenizer from base model {base_model_path}...")
        tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    tokenizer.save_pretrained(output_path)
    print("Done! Merged model saved successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, required=True, help="Base HF model path")
    parser.add_argument("--lora_path", type=str, required=True, help="LoRA checkpoint path")
    parser.add_argument("--output_path", type=str, required=True, help="Output directory")
    args = parser.parse_args()

    merge_lora(args.base_model, args.lora_path, args.output_path)
