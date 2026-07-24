#!/usr/bin/env python3
"""Download Natural Questions from HuggingFace and convert to Phase 3 format.

This script downloads NQ from HuggingFace datasets and converts it to the format
expected by phase3/data.py, avoiding the need to download large gzipped files.
"""

import argparse
import json
from pathlib import Path
from datasets import load_dataset


def clean_text(text: str, max_tokens: int = 384) -> str:
    """Clean and truncate text to max_tokens."""
    if not text:
        return ""
    
    # Basic cleaning
    text = text.replace("``", "\"").replace("''", "\"")
    tokens = text.split()
    
    if max_tokens > 0 and len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
    
    return " ".join(tokens)


def convert_nq_example(item, max_doc_tokens: int = 384):
    """Convert HuggingFace NQ example to Phase 3 format."""
    
    # Extract question
    question = item["question"]["text"].strip()
    
    # Extract answers (short answers)
    answers = []
    if item["annotations"] and len(item["annotations"]) > 0:
        for short_ans in item["annotations"][0].get("short_answers", []):
            if "text" in short_ans:
                answers.append(short_ans["text"].strip())
    
    # If no short answers, use document snippet
    if not answers:
        doc_text = clean_text(item["document"]["text"], max_doc_tokens)
        answers.append(doc_text[:128] + "..." if len(doc_text) > 128 else doc_text)
    
    # Extract document text
    doc_text = clean_text(item["document"]["text"], max_doc_tokens)
    
    # Create document ID
    doc_id = f"nq_{item['id']}"
    
    return {
        "example_id": str(item["id"]),
        "question": question,
        "answers": answers,
        "positive_doc_ids": [doc_id],
        "metadata": {
            "source": "natural_questions",
            "dataset_split": "validation"
        },
        "documents": [{
            "doc_id": doc_id,
            "text": doc_text,
            "metadata": {
                "source": "natural_questions",
                "dataset_split": "validation"
            }
        }]
    }


def main():
    parser = argparse.ArgumentParser(description="Download NQ from HuggingFace for Phase 3")
    parser.add_argument("--output", type=Path, default=Path("phase3/data/nq_sample.jsonl"), 
                       help="Output JSONL file")
    parser.add_argument("--sample-size", type=int, default=500, 
                       help="Number of examples to download")
    parser.add_argument("--max-doc-tokens", type=int, default=384, 
                       help="Max tokens per document")
    parser.add_argument("--split", default="validation", 
                       help="Dataset split to use")
    
    args = parser.parse_args()
    
    print(f"Loading Natural Questions {args.split} split...")
    
    # Load dataset
    try:
        dataset = load_dataset("natural_questions", split=args.split)
        print(f"Loaded {len(dataset)} examples")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Trying alternative approach...")
        dataset = load_dataset("natural_questions", split=f"{args.split}[:{args.sample_size}]")
    
    # Limit to sample size
    if len(dataset) > args.sample_size:
        dataset = dataset.select(range(args.sample_size))
    
    print(f"Processing {len(dataset)} examples...")
    
    # Create output directory
    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert and write
    valid_examples = 0
    with args.output.open("w", encoding="utf-8") as f:
        for item in dataset:
            try:
                converted = convert_nq_example(item, args.max_doc_tokens)
                
                # Skip if no valid question or document
                if not converted["question"] or not converted["documents"][0]["text"]:
                    continue
                
                f.write(json.dumps(converted, ensure_ascii=False) + "\n")
                valid_examples += 1
                
                if valid_examples % 50 == 0:
                    print(f"Processed {valid_examples} examples...")
                    
            except Exception as e:
                print(f"Error processing example {item.get('id', 'unknown')}: {e}")
                continue
    
    print(f"✅ Successfully created {args.output} with {valid_examples} valid examples")
    print(f"📁 File size: {args.output.stat().st_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
