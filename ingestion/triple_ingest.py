import os
from typing import List, Dict
from dotenv import load_dotenv
from pinecone import Pinecone
from chunker import parse_and_chunk_documents

from sentence_transformers import SentenceTransformer
from FlagEmbedding import BGEM3FlagModel
from pinecone_text.sparse import BM25Encoder, SpladeEncoder

load_dotenv()

def batch_upsert(index, vectors: List[Dict], batch_size: int = 100):
    """Upsert vectors in batches to optimize indexing efficiency and latency."""
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i+batch_size]
        index.upsert(vectors=batch)

def ingest_minilm_splade(chunks: List[Dict], pc: Pinecone):
    print("Loading all-MiniLM-L6-v2 for dense and SPLADE...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    splade = SpladeEncoder(device='cpu') 
    index = pc.Index("minilm-splade")
    
    vectors_to_upsert = []
    texts = [c['text'] for c in chunks]
    
    # Dense Embeddings via local HuggingFace
    dense_embeddings = model.encode(texts).tolist()
    
    # Sparse Embeddings
    sparse_embeddings = splade.encode_documents(texts)
    
    for i, c in enumerate(chunks):
        c['metadata']['text'] = texts[i] 
        vectors_to_upsert.append({
            "id": c['id'],
            "values": dense_embeddings[i],
            "sparse_values": sparse_embeddings[i],
            "metadata": c['metadata']
        })
        
    batch_upsert(index, vectors_to_upsert)
    print(f"Upserted {len(vectors_to_upsert)} chunks to minilm-splade")

def ingest_bgesmall_bm25(chunks: List[Dict], pc: Pinecone):
    print("Loading BAAI/bge-small-en-v1.5 and BM25...")
    model = SentenceTransformer('BAAI/bge-small-en-v1.5')
    bm25 = BM25Encoder()
    index = pc.Index("bgesmall-bm25")
    
    texts = [c['text'] for c in chunks]
    # Fit BM25 on this specific corpus and save it for retrieval later
    bm25.fit(texts)
    bm25.dump(os.path.join(os.path.dirname(__file__), "bm25_params.json"))
    print("Saved BM25 corpus parameters to bm25_params.json")
    
    # Dense Embeddings (normalized typical for bge/retrieval)
    dense_embeddings = model.encode(texts, normalize_embeddings=True).tolist()
    
    # Sparse Embeddings
    sparse_embeddings = bm25.encode_documents(texts)
    
    vectors_to_upsert = []
    for i, c in enumerate(chunks):
        c['metadata']['text'] = texts[i]
        vectors_to_upsert.append({
            "id": c['id'],
            "values": dense_embeddings[i],
            "sparse_values": {
                "indices": sparse_embeddings[i]['indices'], 
                "values": sparse_embeddings[i]['values']
            },
            "metadata": c['metadata']
        })
        
    batch_upsert(index, vectors_to_upsert)
    print(f"Upserted {len(vectors_to_upsert)} chunks to bgesmall-bm25")

def ingest_bgem3(chunks: List[Dict], pc: Pinecone):
    print("Loading BAAI/bge-m3 dense/sparse local model...")
    model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=False)
    index = pc.Index("bgem3")
    texts = [c['text'] for c in chunks]
    
    output = model.encode(texts, return_dense=True, return_sparse=True)
    dense_embeddings = output['dense_vecs']
    sparse_outputs = output['lexical_weights'] 
    
    vectors_to_upsert = []
    for i, c in enumerate(chunks):
        sparse_vec = sparse_outputs[i]
        indices = []
        values = []
        for k, v in sparse_vec.items():
            indices.append(int(k))
            values.append(float(v))
            
        c['metadata']['text'] = texts[i]
        vectors_to_upsert.append({
            "id": c['id'],
            "values": dense_embeddings[i].tolist(),
            "sparse_values": {"indices": indices, "values": values},
            "metadata": c['metadata']
        })
        
    batch_upsert(index, vectors_to_upsert)
    print(f"Upserted {len(vectors_to_upsert)} chunks to bgem3")

def run_triple_ingest(data_dir="data"):
    chunks = parse_and_chunk_documents(data_dir)
    if not chunks:
        print("No chunks found. Aborting.")
        return
        
    print(f"Loaded {len(chunks)} chunks.")
    
    pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
    
    # Run pipelines sequentially using the 100% open-source local models
    ingest_minilm_splade(chunks, pc)
    ingest_bgesmall_bm25(chunks, pc)
    ingest_bgem3(chunks, pc)
    
    print("Open-source Ingestion pipelines complete!")

if __name__ == "__main__":
    current_dir = os.path.dirname(__file__)
    data_dir = os.path.join(current_dir, "..", "data")
    run_triple_ingest(data_dir)
