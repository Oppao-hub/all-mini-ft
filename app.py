import os
# pyrefly: ignore [missing-import]
import chromadb
# pyrefly: ignore [missing-import]
import pymupdf4llm
# pyrefly: ignore [missing-import]
from chromadb.utils import embedding_functions
from tqdm import tqdm

# pyrefly: ignore [missing-import]
from experiment import get_test

# 1. Setup Persistent Local Database
db_path = "./my_vector_db"
chroma_client = chromadb.PersistentClient(path=db_path)
# 2. Keep all-MiniLM-L6-v2
minilm_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2",
    device="mps"  
)
# 3. Create or load the collection
# We use a NEW collection name so it doesn't mix with your un-chunked data
collection = chroma_client.get_or_create_collection(
    name="citizens_charter_minilm_chunked", 
    embedding_function=minilm_ef
)
# 4. Check if collection is empty and PDF exists
pdf_path = "docs/NORSU Citizens Charter 2025 - 2nd Edition.pdf"
if collection.count() == 0:
    if os.path.exists(pdf_path):
        print(f"📥 Database empty. Loading PDF: {pdf_path}...")
        
        print("📄 Extracting page text and layout via pymupdf4llm...")
        pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
        
        documents = []
        metadatas = []
        ids = []
        
        # 800 chars is roughly ~200 tokens, safely under MiniLM's 256 token limit!
        CHUNK_SIZE = 800 
        CHUNK_OVERLAP = 150
        
        for page in pages:
            text = page["text"].strip()
            if not text:
                continue
                
            page_num = page["metadata"]["page_number"]
            
            # CHUNKING LOGIC
            for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP):
                chunk = text[i:i + CHUNK_SIZE].strip()
                if len(chunk) < 50:
                    continue
                    
                documents.append(chunk)
                metadatas.append({
                    "source": os.path.basename(pdf_path),
                    "page": page_num
                })
                ids.append(f"p{page_num}_idx{len(documents)}")
        
        # Batch insert
        batch_size = 100
        print("⚡ Generating embeddings and indexing chunks...")
        for i in tqdm(range(0, len(documents), batch_size)):
            end_idx = min(i + batch_size, len(documents))
            collection.add(
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx],
                ids=ids[i:end_idx]
            )
        print(f"✅ Successfully indexed {collection.count()} chunks!")
    else:
        print(f"❌ PDF file not found at '{pdf_path}'")
else:
    print(f"📚 Loaded existing database with {collection.count()} chunks.")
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
        print(f"📍 Match {idx + 1} | Page {meta['page']} | Distance: {dist:.4f}")
        print("-" * 50)
        print(doc)
        print()

# 6. Evaluation Function
def evaluate_model():
    print("\n📊 Running Model Evaluation...")
    
    # STEP 1: Create your "Ground Truth" Test Set
    # (Write a list of questions, and the page number where the answer actually lives in the PDF)
    test_dataset = [
        {"query": "what is charter?", "expected_page": 3},
        {"query": "How many days does it take to process graduation?", "expected_page": 10}, # REPLACE WITH REAL PAGE
        {"query": "What are the requirements for admission?", "expected_page": 15}, # REPLACE WITH REAL PAGE
        {"query": "Who is the university president?", "expected_page": 2}, # REPLACE WITH REAL PAGE
    ]

    test_dataset = get_test()
    
    top_k = 3
    hits = 0
    reciprocal_ranks = []

    for item in test_dataset:
        query = item["query"]
        expected_page = item["expected_page"]

        # Run the search behind the scenes
        results = collection.query(
            query_texts=[query],
            n_results=top_k
        )

        retrieved_metas = results["metadatas"][0]
        retrieved_pages = [meta["page"] for meta in retrieved_metas]

        # Calculate Hit Rate and Rank
        if expected_page in retrieved_pages:
            hits += 1
            # Reciprocal rank is (1 / rank). Rank is 1-indexed.
            rank = retrieved_pages.index(expected_page) + 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)

    # Calculate final scores (no external libraries needed!)
    hit_rate = (hits / len(test_dataset)) * 100
    mrr = sum(reciprocal_ranks) / len(test_dataset)

    print(f"✅ Evaluated {len(test_dataset)} test questions.")
    print(f"  • Hit Rate@{top_k}: {hit_rate:.2f}% (Found correct page in top {top_k} results)")
    print(f"  • Mean Reciprocal Rank (MRR): {mrr:.4f} (1.0 is perfect, meaning it always ranked #1)")

# Test Query or Evaluate
if __name__ == "__main__":
    mode = input("Type '1' to Search, or '2' to Evaluate the Model: ")
    
    if mode == '2':
        evaluate_model()
    else:
        question = input("Ask a question about charter: ")
        search_charter(question)
