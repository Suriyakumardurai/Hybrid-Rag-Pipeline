import os
from typing import List, Dict
from dotenv import load_dotenv
from FlagEmbedding import FlagReranker
from sentence_transformers import CrossEncoder
import numpy as np

load_dotenv()

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def rerank_minilm_cross_encoder(query: str, chunks: List[Dict]) -> List[Dict]:
    """
    Reranks chunks using the local ms-marco-MiniLM-L-6-v2 model.
    Replaces the proprietary Cohere API.
    """
    if not chunks:
        return []
        
    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    docs = [c.get('metadata', {}).get('text', c.get('text', '')) for c in chunks]
    
    pairs = [[query, doc] for doc in docs]
    # Predict returns raw logits for this model
    scores = reranker.predict(pairs)
    
    if isinstance(scores, float):
        scores = [scores]
        
    scored_chunks = []
    for c, s in zip(chunks, scores):
        # Normalize logits to 0.0-1.0 to fit our hard logic safely
        norm_s = sigmoid(float(s))
        if norm_s >= 0.4:
            chunk_copy = c.copy()
            chunk_copy['rerank_score'] = norm_s
            scored_chunks.append(chunk_copy)
            
    scored_chunks.sort(key=lambda x: x['rerank_score'], reverse=True)
    
    # Return surviving Top 5
    return scored_chunks[:5]


def rerank_bge_local(query: str, chunks: List[Dict]) -> List[Dict]:
    """
    Reranks chunks using the local bge-reranker-v2-m3.
    """
    if not chunks:
        return []
        
    # use_fp16=False for general CPU compatibility
    reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=False)
    
    docs = [c.get('metadata', {}).get('text', c.get('text', '')) for c in chunks]
    pairs = [[query, doc] for doc in docs]
    
    # compute_score returning sigmoided scores between 0 and 1 via normalize=True
    scores = reranker.compute_score(pairs, normalize=True)
    
    if isinstance(scores, float):
        scores = [scores]
        
    scored_chunks = []
    for c, s in zip(chunks, scores):
        # Garbage Collection Threshold: Ignore complete zeros (< 0.01)
        if s >= 0.01:
            chunk_copy = c.copy()
            chunk_copy['rerank_score'] = float(s)
            scored_chunks.append(chunk_copy)
            
    # Sort descending
    scored_chunks.sort(key=lambda x: x['rerank_score'], reverse=True)
    
    # Return surviving Top 5
    return scored_chunks[:5]
