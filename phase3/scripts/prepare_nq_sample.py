#!/usr/bin/env python3
"""Create a manageable NaturalQuestions sample for Phase 3 experiments.

This script takes the official `simplified-nq-*.jsonl` (optionally gzipped) file,
performs reservoir sampling to obtain a representative subset with valid long
answers, and emits a JSONL compatible with `phase3/data.py`.

Each output line contains:
    - `example_id`, `question`, `answers`, `positive_doc_ids`
    - optional `query_embedding` placeholder (empty)
    - optional `documents` array when a document snippet has not been emitted yet

Usage:
    python prepare_nq_sample.py \
        --input ~/datasets/nq/simplified-nq-train.jsonl.gz \
        --output phase3/data/nq_sample.jsonl \
        --sample-size 500 \
        --seed 13 \
        --max-doc-tokens 384

The script does not download data; place the original NaturalQuestions file locally.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence


@dataclass
class ParsedExample:
    example_id: str
    question: str
    answers: List[str]
    doc_id: str
    doc_text: str
    metadata: dict


def iter_records(path: Path) -> Iterator[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def clean_token(token: str) -> str:
    if token.startswith("<") and token.endswith(">"):
        return ""
    return token.replace("``", "\"").replace("''", "\"")


def tokens_from_document(record: dict, max_tokens: int) -> Optional[ParsedExample]:
    tokens = record["document_text"].split()
    annotations = record.get("annotations", [])
    long_answer = None
    for ann in annotations:
        la = ann.get("long_answer", {})
        if la and la.get("start_token", -1) >= 0 and la.get("end_token", 0) > la["start_token"]:
            long_answer = la
            break
    if not long_answer:
        return None

    start = max(long_answer["start_token"], 0)
    end = min(long_answer["end_token"], len(tokens))
    snippet_tokens = [clean_token(t) for t in tokens[start:end]]
    snippet_tokens = [t for t in snippet_tokens if t]
    if not snippet_tokens:
        return None
    if max_tokens > 0:
        snippet_tokens = snippet_tokens[:max_tokens]
    doc_text = " ".join(snippet_tokens)

    short_answers: List[str] = []
    for ann in annotations:
        for short in ann.get("short_answers", []):
            s = short.get("start_token")
            e = short.get("end_token")
            if s is None or e is None or s < 0 or e <= s or e > len(tokens):
                continue
            answer_tokens = [clean_token(t) for t in tokens[s:e]]
            answer_tokens = [t for t in answer_tokens if t]
            ans_text = " ".join(answer_tokens)
            if ans_text:
                short_answers.append(ans_text)

    if not short_answers:
        short_answers.append(doc_text[:128])

    doc_id = f"nq_{record['example_id']}"
    metadata = {
        "source": "natural_questions",
        "dataset_split": record.get("dataset", "train"),
    }
    return ParsedExample(
        example_id=str(record["example_id"]),
        question=record["question_text"].strip(),
        answers=short_answers,
        doc_id=doc_id,
        doc_text=doc_text,
        metadata=metadata,
    )


def reservoir_sample(records: Iterable[dict], sample_size: int, max_doc_tokens: int, rng: random.Random) -> List[ParsedExample]:
    reservoir: List[ParsedExample] = []
    seen = 0
    for record in records:
        parsed = tokens_from_document(record, max_doc_tokens=max_doc_tokens)
        if parsed is None or not parsed.question or not parsed.doc_text:
            continue
        if len(reservoir) < sample_size:
            reservoir.append(parsed)
        else:
            j = rng.randint(0, seen)
            if j < sample_size:
                reservoir[j] = parsed
        seen += 1
    return reservoir


def write_dataset(samples: Sequence[ParsedExample], output_path: Path) -> None:
    emitted_docs = set()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fp:
        for sample in samples:
            record = {
                "example_id": sample.example_id,
                "question": sample.question,
                "answers": sample.answers,
                "positive_doc_ids": [sample.doc_id],
                "metadata": sample.metadata,
            }
            if sample.doc_id not in emitted_docs:
                record["documents"] = [
                    {
                        "doc_id": sample.doc_id,
                        "text": sample.doc_text,
                        "metadata": sample.metadata,
                    }
                ]
                emitted_docs.add(sample.doc_id)
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare NaturalQuestions sample for Phase 3.")
    parser.add_argument("--input", type=Path, required=True, help="Path to simplified-nq-*.jsonl[.gz].")
    parser.add_argument("--output", type=Path, required=True, help="Path to output JSONL.")
    parser.add_argument("--sample-size", type=int, default=500, help="Number of examples to sample.")
    parser.add_argument("--seed", type=int, default=13, help="Random seed.")
    parser.add_argument("--max-doc-tokens", type=int, default=384, help="Max tokens kept per document snippet (0 = no limit).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    records = iter_records(args.input)
    samples = reservoir_sample(records, sample_size=args.sample_size, max_doc_tokens=args.max_doc_tokens, rng=rng)
    if not samples:
        raise RuntimeError("No valid NaturalQuestions examples found. Check input file.")
    write_dataset(samples, args.output)
    print(f"Wrote {len(samples)} examples to {args.output}")


if __name__ == "__main__":
    main()
