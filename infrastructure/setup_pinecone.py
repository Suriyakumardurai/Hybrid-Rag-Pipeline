import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

def setup_pinecone_indexes():
    load_dotenv()
    pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))

    # Dimension definitions changed specifically for local OS models:
    # all-MiniLM-L6-v2 -> 384
    # bge-small-en-v1.5 -> 384
    # bge-m3 -> 1024
    indexes_to_create = [
        {"name": "minilm-splade", "dimension": 384},
        {"name": "bgesmall-bm25", "dimension": 384},
        {"name": "bgem3", "dimension": 1024}
    ]

    existing_indexes = pc.list_indexes().names()
    print(f"Existing indexes: {existing_indexes}")

    for idx in indexes_to_create:
        name = idx['name']
        dim = idx['dimension']
        
        if name not in existing_indexes:
            print(f"Creating index '{name}' with dimension {dim}...")
            pc.create_index(
                name=name,
                dimension=dim,
                metric="dotproduct",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            print(f"Successfully created index '{name}'.")
        else:
            print(f"Index '{name}' already exists. Skipping creation.")

if __name__ == "__main__":
    setup_pinecone_indexes()
