import os
import re
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_metadata(chunk_text: str) -> dict:
    """
    Scans the chunk for specific document types, Ticket IDs, or Employee IDs.
    Returns a dictionary of metadata tags.
    """
    metadata = {}
    
    # 1. Regex for Ticket IDs (e.g. TCK-9942)
    ticket_matches = re.findall(r"TCK-\d+", chunk_text)
    if ticket_matches:
        metadata['ticket_ids'] = list(set(ticket_matches))
        
    # 2. Regex for Employee IDs (e.g. EMP-1234)
    emp_matches = re.findall(r"EMP-\d+", chunk_text)
    if emp_matches:
        metadata['employee_ids'] = list(set(emp_matches))
        
    # 3. Simple document type detection
    doc_type_match = re.search(r"Document Type:\s*(.*?)(?:\n|$)", chunk_text)
    if doc_type_match:
        metadata['document_type'] = doc_type_match.group(1).strip()
        
    return metadata

def parse_and_chunk_documents(data_dir="data"):
    """
    Reads text files from data_dir, chunks them, extracts metadata, 
    and returns a list of dictionaries with text and metadata.
    """
    text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=100,
        chunk_overlap=20
    )
    
    all_chunks = []
    
    p = Path(data_dir)
    for file_path in p.glob("**/*.txt"):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
            
            # Split the document
            chunks = text_splitter.split_text(content)
            
            # Process each chunk
            for i, chunk in enumerate(chunks):
                chunk_id = f"{file_path.stem}_chunk_{i}"
                chunk_meta = extract_metadata(chunk)
                # Keep original source in metadata
                chunk_meta['source'] = str(file_path.name)
                
                all_chunks.append({
                    "id": chunk_id,
                    "text": chunk,
                    "metadata": chunk_meta
                })
                
    return all_chunks

if __name__ == "__main__":
    # Test the chunker
    chunks = parse_and_chunk_documents("../data")
    for i, c in enumerate(chunks):
        print(f"--- Chunk {i} ---")
        print(f"ID: {c['id']}")
        print(f"Metadata: {c['metadata']}")
        print(f"Text snippet: {c['text'][:100]}...\n")
