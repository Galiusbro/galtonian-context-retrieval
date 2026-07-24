#!/usr/bin/env python3
"""Download HotpotQA from HuggingFace and convert to Phase 3 format.

This script downloads HotpotQA dataset and converts it to the format
expected by phase3/data.py for multi-hop reasoning experiments.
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


def convert_hotpotqa_example(item, max_doc_tokens: int = 384):
    """Convert HotpotQA example to Phase 3 format."""
    
    # Extract question
    question = item["question"].strip()
    
    # Extract answer
    answer = item["answer"].strip()
    
    # Extract supporting facts (positive documents)
    supporting_facts = item["supporting_facts"]
    positive_doc_ids = []
    documents = []
    
    # Create documents from context
    context = item["context"]
    doc_counter = 0
    
    # Context is a dict with 'title' and 'sentences' keys
    titles = context["title"]
    sentences_list = context["sentences"]
    
    for title, sentences in zip(titles, sentences_list):
        # Create document from title + sentences
        doc_text = f"{title}. " + " ".join(sentences)
        doc_text = clean_text(doc_text, max_doc_tokens)
        
        doc_id = f"hotpot_{item['id']}_doc_{doc_counter}"
        
        # Check if this document contains supporting facts
        is_positive = False
        supporting_titles = supporting_facts["title"]
        supporting_sent_ids = supporting_facts["sent_id"]
        
        for fact_title, fact_sent_id in zip(supporting_titles, supporting_sent_ids):
            if fact_title == title:
                is_positive = True
                break
        
        if is_positive:
            positive_doc_ids.append(doc_id)
        
        documents.append({
            "doc_id": doc_id,
            "text": doc_text,
            "metadata": {
                "source": "hotpotqa",
                "title": title,
                "is_supporting_fact": is_positive,
                "dataset_split": "train"
            }
        })
        
        doc_counter += 1
    
    return {
        "example_id": str(item["id"]),
        "question": question,
        "answers": [answer],
        "positive_doc_ids": positive_doc_ids,
        "metadata": {
            "source": "hotpotqa",
            "type": item.get("type", "unknown"),
            "level": item.get("level", "unknown"),
            "supporting_facts_count": len(supporting_facts),
            "total_docs": len(documents),
            "dataset_split": "train"
        },
        "documents": documents
    }


def main():
    parser = argparse.ArgumentParser(description="Download HotpotQA from HuggingFace for Phase 3")
    parser.add_argument("--output", type=Path, default=Path("phase3/data/hotpotqa_sample.jsonl"), 
                       help="Output JSONL file")
    parser.add_argument("--sample-size", type=int, default=1000, 
                       help="Number of examples to download")
    parser.add_argument("--max-doc-tokens", type=int, default=384, 
                       help="Max tokens per document")
    parser.add_argument("--split", default="train", 
                       help="Dataset split to use")
    
    args = parser.parse_args()
    
    print(f"Loading HotpotQA {args.split} split...")
    
    # Load dataset
    try:
        dataset = load_dataset("hotpot_qa", "distractor", split=args.split)
        print(f"Loaded {len(dataset)} examples")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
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
                converted = convert_hotpotqa_example(item, args.max_doc_tokens)
                
                # Skip if no valid question or documents
                if not converted["question"] or not converted["documents"]:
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
