#!/usr/bin/env python3
"""Add query embeddings to HotpotQA dataset for GCR retriever."""

import argparse
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer


def add_query_embeddings(
    input_path: Path,
    output_path: Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 32,
) -> None:
    """Add query embeddings to dataset."""
    
    print(f"Loading dataset from {input_path}...")
    model = SentenceTransformer(model_name)
    
    # Process dataset line by line
    with input_path.open("r", encoding="utf-8") as infile, \
         output_path.open("w", encoding="utf-8") as outfile:
        
        for line_no, line in enumerate(infile, 1):
            record = json.loads(line)
            
            # Add query embedding
            question = record["question"]
            query_embedding = model.encode([question], convert_to_numpy=True)[0].tolist()
            record["query_embedding"] = query_embedding
            
            # Write updated record
            outfile.write(json.dumps(record, ensure_ascii=False) + "\n")
            
            if line_no % 10 == 0:
                print(f"Processed {line_no} examples...")


def main():
    parser = argparse.ArgumentParser(description="Add query embeddings to HotpotQA dataset")
    parser.add_argument("--input", type=Path, default=Path("phase3/data/hotpotqa_sample.jsonl"),
                       help="Input dataset file")
    parser.add_argument("--output", type=Path, default=Path("phase3/data/hotpotqa_sample_with_embeddings.jsonl"),
                       help="Output dataset file")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Sentence transformer model")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    
    args = parser.parse_args()
    
    # Create output directory
    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    add_query_embeddings(
        input_path=args.input,
        output_path=args.output,
        model_name=args.model,
        batch_size=args.batch_size,
    )
    
    print(f"✅ Added query embeddings to {args.output}")


if __name__ == "__main__":
    main()


