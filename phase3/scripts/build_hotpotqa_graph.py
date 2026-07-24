#!/usr/bin/env python3
"""Build GCR graph for HotpotQA dataset.

This script creates a k-NN graph from HotpotQA documents using sentence embeddings.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer

from phase3.data import load_dataset_from_jsonl


def build_graph_from_dataset(
    dataset_path: Path,
    output_graph_path: Path,
    output_mapping_path: Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    k: int = 30,
    batch_size: int = 32,
) -> None:
    """Build k-NN graph from HotpotQA dataset."""
    
    print(f"Loading dataset from {dataset_path}...")
    dataset = load_dataset_from_jsonl(dataset_path)
    
    print(f"Loaded {len(dataset.examples)} examples with {len(dataset.corpus.documents)} documents")
    
    # Prepare documents
    doc_ids = list(dataset.corpus.documents.keys())
    doc_texts = [dataset.corpus.documents[doc_id].text for doc_id in doc_ids]
    
    print(f"Computing embeddings with {model_name}...")
    model = SentenceTransformer(model_name)
    
    # Compute embeddings in batches
    embeddings = []
    for i in range(0, len(doc_texts), batch_size):
        batch_texts = doc_texts[i:i + batch_size]
        batch_embeddings = model.encode(batch_texts, convert_to_numpy=True)
        embeddings.append(batch_embeddings)
        print(f"Processed {min(i + batch_size, len(doc_texts))}/{len(doc_texts)} documents")
    
    embeddings = np.vstack(embeddings)
    print(f"Computed embeddings shape: {embeddings.shape}")
    
    # Build k-NN graph
    print(f"Building k-NN graph with k={k}...")
    from sklearn.neighbors import NearestNeighbors
    
    nbrs = NearestNeighbors(n_neighbors=k+1, metric='cosine').fit(embeddings)
    distances, indices = nbrs.kneighbors(embeddings)
    
    # Convert to adjacency list format
    adjacency = []
    weights = []
    
    for i in range(len(embeddings)):
        # Skip self-connection (first neighbor)
        neighbors = indices[i][1:]  # Remove self
        neighbor_weights = 1.0 - distances[i][1:]  # Convert distance to similarity
        
        adjacency.append(neighbors)
        weights.append(neighbor_weights)
    
    # Create clusters (simple approach: one cluster per document for now)
    clusters = np.arange(len(embeddings), dtype=int)
    
    # Create positions (2D projection for visualization)
    from sklearn.manifold import TSNE
    print("Computing 2D positions with t-SNE...")
    positions = TSNE(n_components=2, random_state=42).fit_transform(embeddings)
    
    # Save graph
    print(f"Saving graph to {output_graph_path}...")
    np.savez_compressed(
        output_graph_path,
        embeddings=embeddings.astype(np.float32),
        adjacency=adjacency,
        weights=weights,
        clusters=clusters.astype(np.int64),
        positions=positions.astype(np.float32),
    )
    
    # Save mapping
    print(f"Saving mapping to {output_mapping_path}...")
    node_to_doc = {str(i): doc_id for i, doc_id in enumerate(doc_ids)}
    mapping_data = {
        "node_to_doc": node_to_doc,
        "model_name": model_name,
        "k": k,
        "n_documents": len(doc_ids),
    }
    
    with output_mapping_path.open("w", encoding="utf-8") as f:
        json.dump(mapping_data, f, indent=2)
    
    print("✅ Graph construction completed!")
    print(f"   - Nodes: {len(embeddings)}")
    print(f"   - Embedding dimension: {embeddings.shape[1]}")
    print(f"   - Average neighbors per node: {np.mean([len(adj) for adj in adjacency]):.1f}")


def main():
    parser = argparse.ArgumentParser(description="Build GCR graph for HotpotQA")
    parser.add_argument("--dataset", type=Path, default=Path("phase3/data/hotpotqa_sample.jsonl"),
                       help="Path to HotpotQA dataset")
    parser.add_argument("--output-graph", type=Path, default=Path("graphs/hotpotqa_graph_sample.npz"),
                       help="Output graph file")
    parser.add_argument("--output-mapping", type=Path, default=Path("graphs/hotpotqa_graph_mapping.json"),
                       help="Output mapping file")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Sentence transformer model")
    parser.add_argument("--k", type=int, default=30, help="Number of neighbors")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for embeddings")
    
    args = parser.parse_args()
    
    # Create output directories
    args.output_graph.parent.mkdir(parents=True, exist_ok=True)
    args.output_mapping.parent.mkdir(parents=True, exist_ok=True)
    
    build_graph_from_dataset(
        dataset_path=args.dataset,
        output_graph_path=args.output_graph,
        output_mapping_path=args.output_mapping,
        model_name=args.model,
        k=args.k,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()


