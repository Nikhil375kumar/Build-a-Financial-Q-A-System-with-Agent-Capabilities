# chunk_processor.py (Improved Version)
import os
import json
import re
from config import DATA_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from langchain.text_splitter import RecursiveCharacterTextSplitter

def load_json_files(data_dir: str):
    """Load all JSON files from the dataset directory."""
    json_data = []
    for filename in os.listdir(data_dir):
        if filename.endswith('.json'):
            file_path = os.path.join(data_dir, filename)
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                json_data.append(data)
    return json_data

def extract_main_content(full_text: str, company: str) -> str:
    """
    Final optimized version to extract only narrative content, skipping all TOCs.
    """
    # Target the main narrative sections
    target_sections = [
        r"ITEM\s+1A\s*[.•]?\s*RISK FACTORS",
        r"ITEM\s+7\s*[.•]?\s*MANAGEMENT'S DISCUSSION",
        r"ITEM\s+8\s*[.•]?\s*FINANCIAL STATEMENTS",
        r"RESULTS OF OPERATIONS",
        r"FINANCIAL CONDITION",
        r"LIQUIDITY AND CAPITAL RESOURCES"
    ]
    
    # Find the best starting point
    best_start = 0
    best_pattern = ""
    for pattern in target_sections:
        match = re.search(pattern, full_text, re.IGNORECASE)
        if match and match.start() > best_start:
            best_start = match.start()
            best_pattern = pattern
    
    # If we found a good starting point, skip ahead to avoid TOC
    if best_start > 0:
        # Start 2000 characters after the section header to skip TOC
        narrative_start = best_start + 2000
        print(f"✅ For {company}, found '{best_pattern}', starting narrative at {narrative_start}")
        return full_text[narrative_start:]
    
    # Fallbacks
    toc_patterns = [r"ITEM\s+1\s*[.•]?\s*BUSINESS", r"PART I", r"PART II"]
    for pattern in toc_patterns:
        match = re.search(pattern, full_text, re.IGNORECASE)
        if match:
            start_index = match.start() + 8000  # Skip more TOC content
            print(f"⚠️  For {company}, using TOC fallback: '{pattern}' + 8000 chars")
            return full_text[start_index:]
    
    print(f"❌ For {company}, using ultimate fallback: 15000 chars")
    return full_text[15000:]

def process_chunks():
    """Process all JSON files into properly sized chunks with metadata."""
    json_data = load_json_files(DATA_DIR)
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    
    all_documents = []
    
    for company_data in json_data:
        company = company_data['company']
        year = company_data['year']
        
        # Combine all text from original chunks
        full_text = " ".join([chunk['text'] for chunk in company_data['chunks']])
        
        # Extract only the main content
        main_content = extract_main_content(full_text, company)
        print(f"📊 {company} {year}: Original {len(full_text):,} chars -> Main Content {len(main_content):,} chars")
        
        # Split into proper chunks
        chunks = text_splitter.split_text(main_content)
        
        # Add metadata to each chunk
        for i, chunk_text in enumerate(chunks):
            all_documents.append({
                "text": chunk_text,
                "metadata": {
                    "company": company,
                    "year": year,
                    "chunk_id": i,
                    "source": f"{company}_{year}_10K"
                }
            })
    
    print(f"\n✅ Processed {len(all_documents)} chunks from {len(json_data)} files")
    return all_documents

def preview_chunks(documents: list, num_samples: int = 5):
    """Preview sample chunks to understand the data quality."""
    print(f"\n🔍 Preview of {num_samples} sample chunks:")
    print("=" * 80)
    
    # Show samples from different companies and later chunks
    sample_indices = [0, 1, 2, 50, 100]  # Get some later chunks too
    
    for i, idx in enumerate(sample_indices):
        if idx < len(documents):
            doc = documents[idx]
            print(f"\nSample {i+1} (Index {idx}):")
            print(f"Company: {doc['metadata']['company']}")
            print(f"Year: {doc['metadata']['year']}")
            print(f"Chunk ID: {doc['metadata']['chunk_id']}")
            print(f"Text Length: {len(doc['text'])} characters")
            print("-" * 40)
            print("Text Preview:")
            # Show first 300 characters
            preview = doc['text'][:300]
            print(preview + "..." if len(doc['text']) > 300 else doc['text'])
            print("=" * 80)

if __name__ == "__main__":
    documents = process_chunks()
    preview_chunks(documents, num_samples=5)