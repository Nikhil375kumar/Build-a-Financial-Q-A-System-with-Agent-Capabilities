# vector_store.py
import chromadb
from chromadb.config import Settings
from chunk_processor import process_chunks
import os
from sentence_transformers import SentenceTransformer
import numpy as np

# Import config variables correctly
try:
    from config import CHROMA_DB_PATH
except ImportError:
    # Fallback if config.py doesn't exist or doesn't have this variable
    CHROMA_DB_PATH = "./chroma_db"

class VectorStore:
    def __init__(self):
        try:
            # Check if path exists or create it
            os.makedirs(CHROMA_DB_PATH, exist_ok=True)
            self.client = chromadb.PersistentClient(
                path=CHROMA_DB_PATH, 
                settings=Settings(allow_reset=True)
            )
            
            # Initialize local embedding model
            print("🔄 Loading sentence transformer model...")
            self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
            
            print("✅ VectorStore initialized successfully")
            
        except Exception as e:
            print(f"❌ Error initializing VectorStore: {e}")
            raise
    
    def get_embeddings(self, texts: list):
        """Get embeddings using SentenceTransformers (free, local)"""
        try:
            embeddings = self.embedding_model.encode(texts, convert_to_numpy=True)
            return embeddings.tolist()
        except Exception as e:
            print(f"❌ Error getting embeddings: {e}")
            raise
    
    def create_vector_store(self):
        """Create and populate the vector store"""
        try:
            documents = process_chunks()
            print(f"📄 Processed {len(documents)} chunks")
            
            # Delete existing collection if it exists
            try:
                self.client.delete_collection("sec_filings")
                print("♻️ Deleted existing collection")
            except:
                print("ℹ️ No existing collection to delete")
            
            collection = self.client.get_or_create_collection(name="sec_filings")
            
            # Prepare data
            texts = [doc["text"] for doc in documents]
            metadatas = [doc["metadata"] for doc in documents]
            ids = [f"{meta['company']}_{meta['year']}_{meta['chunk_id']}" for meta in metadatas]
            
            # Get embeddings with progress tracking
            print("🔄 Generating embeddings locally...")
            
            # Process in batches to avoid memory issues
            batch_size = 100
            for i in range(0, len(texts), batch_size):
                end_idx = min(i + batch_size, len(texts))
                batch_texts = texts[i:end_idx]
                
                print(f"📦 Processing batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
                
                try:
                    batch_embeddings = self.get_embeddings(batch_texts)
                    
                    # Add to collection
                    collection.add(
                        documents=batch_texts,
                        metadatas=metadatas[i:end_idx],
                        ids=ids[i:end_idx],
                        embeddings=batch_embeddings
                    )
                    
                    print(f"✅ Added batch {i//batch_size + 1}")
                    
                except Exception as e:
                    print(f"❌ Error processing batch {i//batch_size + 1}: {e}")
                    continue
            
            print(f"✅ Vector store created with {collection.count()} documents")
            return collection
            
        except Exception as e:
            print(f"❌ Error creating vector store: {e}")
            raise

if __name__ == "__main__":
    try:
        vs = VectorStore()
        vs.create_vector_store()
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()