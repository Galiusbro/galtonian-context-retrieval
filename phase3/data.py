from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence


@dataclasses.dataclass
class Document:
    doc_id: str
    text: str
    title: Optional[str] = None
    metadata: Optional[Dict[str, str]] = None


@dataclasses.dataclass
class EvaluationExample:
    example_id: str
    question: str
    answers: Sequence[str]
    positive_doc_ids: Sequence[str]
    negative_doc_ids: Optional[Sequence[str]] = None
    query_embedding: Optional[List[float]] = None
    metadata: Optional[Dict[str, str]] = None


@dataclasses.dataclass
class EvaluationBatch:
    examples: List[EvaluationExample]


@dataclasses.dataclass
class Corpus:
    documents: Dict[str, Document]

    def get(self, doc_id: str) -> Optional[Document]:
        return self.documents.get(doc_id)

    def texts(self) -> Iterable[str]:
        for doc in self.documents.values():
            yield doc.text


@dataclasses.dataclass
class EvaluationDataset:
    corpus: Corpus
    examples: List[EvaluationExample]

    def batches(self, batch_size: int) -> Iterator[EvaluationBatch]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        for idx in range(0, len(self.examples), batch_size):
            yield EvaluationBatch(examples=self.examples[idx : idx + batch_size])


def load_dataset_from_jsonl(path: Path) -> EvaluationDataset:
    """Load dataset from JSONL file.

    Expected JSONL schema:
    {
        "example_id": "...",
        "question": "...",
        "answers": ["...", ...],
        "positive_doc_ids": ["doc_a", ...],
        "query_embedding": [...],                # optional
        "metadata": {...},                       # optional
        "documents": [                           # may appear on the first line only, or in a separate файлом
            {"doc_id": "...", "text": "...", "title": "...", "metadata": {...}},
            ...
        ]
    }
    """

    documents: Dict[str, Document] = {}
    examples: List[EvaluationExample] = []

    with path.open("r", encoding="utf-8") as fp:
        for line_no, raw in enumerate(fp, start=1):
            record = json.loads(raw)

            if "documents" in record:
                for entry in record["documents"]:
                    doc = Document(
                        doc_id=str(entry["doc_id"]),
                        text=entry["text"],
                        title=entry.get("title"),
                        metadata=entry.get("metadata"),
                    )
                    documents[doc.doc_id] = doc

            example = EvaluationExample(
                example_id=str(record["example_id"]),
                question=record["question"],
                answers=record.get("answers", []),
                positive_doc_ids=[str(doc_id) for doc_id in record.get("positive_doc_ids", [])],
                negative_doc_ids=[str(doc_id) for doc_id in record.get("negative_doc_ids", [])]
                if record.get("negative_doc_ids")
                else None,
                query_embedding=record.get("query_embedding"),
                metadata=record.get("metadata"),
            )
            examples.append(example)

    corpus = Corpus(documents=documents)
    return EvaluationDataset(corpus=corpus, examples=examples)


def load_corpus_from_json(path: Path) -> Corpus:
    data = json.loads(path.read_text(encoding="utf-8"))
    documents = {
        str(entry["doc_id"]): Document(
            doc_id=str(entry["doc_id"]),
            text=entry["text"],
            title=entry.get("title"),
            metadata=entry.get("metadata"),
        )
        for entry in data
    }
    return Corpus(documents=documents)
