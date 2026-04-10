import os
import json
import asyncio
from typing import List, Dict
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from routing.semantic_router import route_query
from reranking.cross_encoders import rerank_minilm_cross_encoder, rerank_bge_local

from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from pinecone_text.sparse import BM25Encoder, SpladeEncoder
from FlagEmbedding import BGEM3FlagModel
from dotenv import load_dotenv

load_dotenv()

pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

print("Loading local embeddings models...")
model_minilm = SentenceTransformer('all-MiniLM-L6-v2')
model_bgesmall = SentenceTransformer('BAAI/bge-small-en-v1.5')
bge_m3_model = BGEM3FlagModel('BAAI/bge-m3', use_fp16=False)

splade = SpladeEncoder(device='cpu')
bm25 = BM25Encoder()

bm25_params_path = os.path.join(os.path.dirname(__file__), '..', 'ingestion', 'bm25_params.json')
if os.path.exists(bm25_params_path):
    bm25.load(bm25_params_path)

def fetch_pinecone_sync(index_name: str, query: str, route_rules: dict, dense_vec: list, sparse_vec: dict) -> List[Dict]:
    if route_rules['strategy'] == "direct_response":
        return []
        
    index = pc.Index(index_name)
    filter_dict = route_rules.get("filter")
    top_k = route_rules.get("top_k", 5)
    alpha = route_rules.get("alpha", 0.5)
    
    query_kwargs = {"top_k": top_k, "include_metadata": True}
    if filter_dict:
        query_kwargs["filter"] = filter_dict
        
    if dense_vec:
        query_kwargs["vector"] = dense_vec
    if sparse_vec and alpha is not None:
        query_kwargs["sparse_vector"] = sparse_vec
        query_kwargs["alpha"] = alpha
        
    try:
        res = index.query(**query_kwargs)
        return [{"id": m.id, "text": m.metadata.get("text", "")} for m in res.matches]
    except Exception as e:
        print(f"Pinecone query error on {index_name}: {e}")
        return []

async def fetch_pinecone_async(*args, **kwargs):
    return await asyncio.to_thread(fetch_pinecone_sync, *args, **kwargs)


async def run_minilm_splade_pipeline(question: str) -> List[Dict]:
    rules = route_query(question)
    if rules['strategy'] == "direct_response":
        return []
        
    dense_vec = model_minilm.encode([question]).tolist()[0]
    sparse_vec = splade.encode_queries([question])[0]
    
    chunks = await fetch_pinecone_async("minilm-splade", question, rules, dense_vec, sparse_vec)
    surviving = await asyncio.to_thread(rerank_minilm_cross_encoder, question, chunks)
    return surviving


async def run_bgesmall_bm25_pipeline(question: str) -> List[Dict]:
    rules = route_query(question)
    if rules['strategy'] == "direct_response":
        return []
        
    dense_vec = model_bgesmall.encode([question], normalize_embeddings=True).tolist()[0]
    sparse_vec = bm25.encode_queries([question])[0]
    
    chunks = await fetch_pinecone_async("bgesmall-bm25", question, rules, dense_vec, {"indices": sparse_vec["indices"], "values": sparse_vec["values"]})
    surviving = await asyncio.to_thread(rerank_minilm_cross_encoder, question, chunks)
    return surviving


async def run_bgem3_local_pipeline(question: str) -> List[Dict]:
    rules = route_query(question)
    if rules['strategy'] == "direct_response":
        return []
        
    output = bge_m3_model.encode([question], return_dense=True, return_sparse=True)
    dense_vec = output['dense_vecs'][0].tolist()
    
    s_vec = output['lexical_weights'][0]
    sparse_vec = {"indices": [int(k) for k in s_vec.keys()], "values": [float(v) for v in s_vec.values()]}
    
    chunks = await fetch_pinecone_async("bgem3", question, rules, dense_vec, sparse_vec)
    surviving = await asyncio.to_thread(rerank_bge_local, question, chunks)
    return surviving


async def evaluate_pipelines(dataset_path: str):
    with open(dataset_path, 'r') as f:
        dataset = json.load(f)
        
    results = {"minilm_splade": [], "bgesmall_bm25": [], "bgem3_native": []}
    
    for item in dataset:
        print(f"Evaluating: {item['question']}")
        rules = route_query(item['question'])
        if rules['strategy'] == "direct_response":
            print(f"Skipping out of domain question: {item['question']}")
            continue
            
        res_m = await run_minilm_splade_pipeline(item['question'])
        res_bs = await run_bgesmall_bm25_pipeline(item['question'])
        res_bm3 = await run_bgem3_local_pipeline(item['question'])
        
        results["minilm_splade"].append({
            "question": item['question'], "ground_truth": item['ground_truth'], "contexts": [c['text'] for c in res_m]
        })
        results["bgesmall_bm25"].append({
            "question": item['question'], "ground_truth": item['ground_truth'], "contexts": [c['text'] for c in res_bs]
        })
        results["bgem3_native"].append({
            "question": item['question'], "ground_truth": item['ground_truth'], "contexts": [c['text'] for c in res_bm3]
        })
        
    with open("bake_off_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Metrics generation complete. Run score_ragas.py.")

if __name__ == "__main__":
    current_dir = os.path.dirname(__file__)
    golden_path = os.path.join(current_dir, "golden_dataset.json")
    asyncio.run(evaluate_pipelines(golden_path))
