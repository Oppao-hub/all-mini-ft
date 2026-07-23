import os
import chromadb
import pymupdf4llm
from chromadb.utils import embedding_functions
from tqdm import tqdm

# 1. Setup Persistent Local Database
db_path = "./my_vector_db"
chroma_client = chromadb.PersistentClient(path=db_path)

# 2. Setup Embedding Function using Apple Silicon (M1/M2/M3)
minilm_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2",
    device="mps"  # Forces Apple Silicon acceleration
)

# 3. Create or load the collection
# We use a dedicated collection name for this PDF
collection = chroma_client.get_or_create_collection(
    name="citizens_charter_db", 
    embedding_function=minilm_ef
)

# 4. Check if collection is empty and PDF exists
pdf_path = "docs/NORSU Citizens Charter 2025 - 2nd Edition.pdf"

if collection.count() == 0:
    if os.path.exists(pdf_path):
        print(f"📥 Database empty. Loading PDF: {pdf_path}...")
        
        # Extract pages as Markdown chunks
        print("📄 Extracting page text and layout via pymupdf4llm...")
        pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
        print(f"Loaded {len(pages)} pages.")
        
        # Prepare lists for batch ingestion
        documents = []
        metadatas = []
        ids = []
        
        for page in pages:
            text = page["text"].strip()
            # Skip completely blank pages
            if not text:
                continue
                
            page_num = page["metadata"]["page_number"]
            
            documents.append(text)
            metadatas.append({
                "source": os.path.basename(pdf_path),
                "page": page_num
            })
            ids.append(f"page_{page_num}")
        
        # Batch insert to avoid overloading memory or ChromaDB in one go
        batch_size = 100
        print("⚡ Generating embeddings and indexing pages in batches...")
        for i in tqdm(range(0, len(documents), batch_size)):
            end_idx = min(i + batch_size, len(documents))
            collection.add(
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx],
                ids=ids[i:end_idx]
            )
        print(f"✅ Successfully indexed {collection.count()} pages!")
    else:
        print(f"❌ PDF file not found at '{pdf_path}'. Please place it in the docs/ folder.")
else:
    print(f"📚 Loaded existing database with {collection.count()} indexed pages.")

# 5. Query Function
def search_charter(query_text, n_results=3):
    print(f"\n🔍 Searching for: '{query_text}'")
    results = collection.query(
        query_texts=[query_text],
        n_results=n_results
    )
    
    for idx in range(len(results["documents"][0])):
        doc = results["documents"][0][idx]
        meta = results["metadatas"][0][idx]
        dist = results["distances"][0][idx]
        
        print("-" * 50)
        print(f"📍 Match {idx + 1} | Source: {meta['source']} (Page {meta['page']}) | Distance: {dist:.4f}")
        print("-" * 50)
        print(doc[:600] + ("..." if len(doc) > 600 else ""))
        print()

# Test Query
question = input("Ask a question about charter: ")

search_charter(question)