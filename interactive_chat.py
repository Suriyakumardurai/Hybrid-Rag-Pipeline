import os
import asyncio
import sys
from dotenv import load_dotenv

# Import the winning pipeline from our matrix
from evaluation.bake_off_matrix import run_bgem3_local_pipeline

def main():
    # To ignore huggingface warnings crowding the chat
    import warnings
    warnings.filterwarnings("ignore")

    print("\n" + "="*60)
    print("🤖 THE OPEN-SOURCE HYBRID RAG TERMINAL")
    print("Stack: Semantic Router -> Pinecone Hybrid Search (Dense + Sparse) -> Local BGE Re-Ranker")
    print("="*60 + "\n")
    
    while True:
        try:
            query = input("\nAsk a question (or type 'quit'): ")
            if query.lower() in ['quit', 'exit', 'q']:
                print("\nShutting down RAG...")
                break
            if not query.strip():
                continue
                
            print("\n[System]: Analyzing Intent, querying Pinecone, and mathematically Re-ranking...")
            
            # Fire the BGE-M3 pipeline (which executes the alpha-blended hybrid Pinecone search natively)
            results = asyncio.run(run_bgem3_local_pipeline(query))
            
            if not results:
                print("\n❌ RAG Engine found no results.")
                print("   (The Zero-LLM Router likely decided this was out-of-domain and completely bypassed the database!)")
            else:
                print(f"\n✅ RAG Sequence Complete. Returning Top {len(results)} exact chunks:")
                for i, res in enumerate(results):
                    # We can visualize exactly what the pipeline retrieved as the grounding context!
                    score = res.get('rerank_score', 'N/A')
                    if isinstance(score, float):
                        score = f"{score:.3f}"
                    print(f"\n--- Context Source {i+1} [Rerank Check: {score}] ---")
                    print(res['text'])
                    
        except KeyboardInterrupt:
            print("\nShutting down RAG...")
            break

if __name__ == "__main__":
    load_dotenv()
    main()
