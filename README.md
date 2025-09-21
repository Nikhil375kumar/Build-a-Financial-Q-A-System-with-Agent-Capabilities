<<<<<<< HEAD
#  Financial Q&A System with RAG + Agent Capabilities

This project implements a Retrieval-Augmented Generation (RAG) system with agentic query decomposition to answer financial questions about Google (GOOGL), Microsoft (MSFT), and NVIDIA (NVDA) using their 10-K filings (2022–2024).  

The system is designed to:  
- Retrieve relevant context from filings using embeddings + vector search  
- Handle complex queries via query decomposition and multi-step reasoning  
- Return answers in a structured JSON format** with **sources and reasoning  

---

##  Features
- **Automated SEC 10-K Scraper** → downloads and parses filings  
- **Data Cleaning & Chunking** → filters out TOC/junk, focuses on Risk, MD&A, Financials  
- **Embeddings + Vector Store** → sentence-transformers + ChromaDB persistent storage  
- **Agentic Query Engine** → decomposes queries (LLM-powered + rule-based fallback)  
- **JSON Output** → with answer, reasoning, sub-queries, and sources  
- **Streamlit UI** → interactive interface for exploration  

---

##  Setup Instructions

### 1. Clone repository
```bash
git clone https://github.com/Nikhil375kumar/Build-a-Financial-Q-A-System-with-Agent-Capabilities
cd financial-rag-agent
````

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

> ⚠️ If no key is provided, the system runs in **offline mode**: retrieval works but synthesis falls back to a local heuristic summarizer.

### 5. Build dataset + vector store

```bash
python scrapper.py         # Downloads SEC 10-Ks into dataset/
python chunk_processor.py  # Cleans and chunks filings
python vector_store.py     # Embeds + stores chunks in ChromaDB
```

### 6. Run query agent (CLI mode)

```bash
python query_agent.py
```

### 7. Run Streamlit app (UI mode)

```bash
streamlit run app.py
```

---

##  Project Structure

```
├── scrapper.py         # Downloads SEC filings (2022–2024) for GOOGL/MSFT/NVDA
├── extractor.py        # Loads and previews raw dataset JSONs
├── config.py           # Centralized config (paths, models, mappings)
├── chunk_processor.py  # Cleans filings, removes TOC, splits into semantic chunks
├── vector_store.py     # Embeds text chunks and persists ChromaDB vector store
├── query_agent.py      # Agent logic: decomposition, retrieval, synthesis
├── app.py              # Streamlit web app for interactive queries
├── requirements.txt    # Python dependencies
└── README.md           # Setup + design explanation
```

---

##  Design Choices

### 🔹 Chunking Strategy

* Used **RecursiveCharacterTextSplitter** with:

  * `chunk_size = 1000`
  * `chunk_overlap = 200`
* Regex-based section detection to **skip TOC-heavy content**.
* Prioritized **narrative-heavy sections**:

  * `Item 1A – Risk Factors`
  * `Item 7 – MD&A (Management’s Discussion and Analysis)`
  * `Item 8 – Financial Statements`

This ensures chunks have **semantic completeness** and are more useful for retrieval.

---

### 🔹 Embedding Model

* **SentenceTransformers `all-MiniLM-L6-v2`** (local, free, fast).
* Vector dimension: `384`.
* Chosen for **low latency + small memory footprint** (good for hackathon sprint).
* Configurable in `config.py` — can swap to `multi-qa-mpnet-base-dot-v1` (higher semantic accuracy).

---

### 🔹 Vector Store

* **ChromaDB Persistent Client** (`./chroma_db`).
* Stores each chunk with metadata:

  ```json
  {
    "company": "MSFT",
    "year": "2023",
    "chunk_id": 42,
    "source": "MSFT_2023_10K"
  }
  ```
* Query supports filters (`company`, `year`) for **narrowed retrieval**.
* Top-K similarity search (`n_results=5`) with cosine similarity.

---

### 🔹 Agent / Query Decomposition

* **Groq LLaMA-3.1-8B-Instant** used for query decomposition & synthesis.
* If Groq unavailable → **rule-based fallback**:

  * Regex for `companies` (GOOGL/MSFT/NVDA)
  * Regex for `years` (2022/2023/2024)
  * Heuristics for query type: “compare”, “growth”, “percentage”
* Sub-queries executed independently → results merged.

---

### 🔹 Answer Synthesis

* LLM prompt instructs model to:

  * Only use retrieved context
  * Output JSON (`answer`, `reasoning`, `sources`)
* If LLM unavailable → fallback concatenates top chunks.

Example output:

```json
{
  "query": "Which company had the highest operating margin in 2023?",
  "answer": "Microsoft had the highest operating margin at 42.1% in 2023.",
  "reasoning": "Compared operating margins retrieved for MSFT, GOOGL, NVDA from 2023 filings.",
  "sub_queries": ["MSFT operating margin 2023", "GOOGL operating margin 2023", "NVDA operating margin 2023"],
  "sources": [
    {"company": "MSFT", "year": "2023", "excerpt": "Operating margin was 42.1%..."}
  ]
}
```

---

### 🔹 Evaluation Coverage

The system answers **all 5 required query types**:

1. **Basic Metric** → *“What was Microsoft’s total revenue in 2023?”*
2. **YoY Comparison** → *“How did NVIDIA’s data center revenue grow 2022→2023?”*
3. **Cross-Company** → *“Which company had the highest operating margin in 2023?”*
4. **Segment Analysis** → *“What percentage of Google’s 2023 revenue came from cloud?”*
5. **AI Strategy** → *“Compare AI investments in 2024 filings.”*

---

## 📊 Data Scope

* **Companies**: Google (GOOGL), Microsoft (MSFT), NVIDIA (NVDA)
* **Years**: 2022, 2023, 2024
* **Docs**: 9 filings total (3 companies × 3 years)
* **Source**: SEC EDGAR

---

## 🧪 Testing

Run the test harness:

```bash
python query_agent.py
```

Covers all **5 query categories** with printed JSON outputs.

---

## ❤️ Acknowledgements

* [SEC EDGAR](https://www.sec.gov/edgar/searchedgar/companysearch.html)
* [ChromaDB](https://www.trychroma.com/)
* [SentenceTransformers](https://www.sbert.net/)
* [Streamlit](https://streamlit.io/)
* [Groq](https://groq.com/)

---

## ✨ Summary

This project demonstrates:

* End-to-end **RAG engineering** (scraping → preprocessing → embeddings → retrieval → synthesis).
* **Agentic orchestration** for multi-step reasoning.
* Clean, modular code with fallback mechanisms.
* Assignment-ready implementation in \~2–3 hours.

=======
# Build-a-Financial-Q-A-System-with-Agent-Capabilities
This project implements a Retrieval-Augmented Generation (RAG) system with agentic query decomposition to answer financial questions about Google (GOOGL), Microsoft (MSFT), and NVIDIA (NVDA) using their 10-K filings (2022–2024)
>>>>>>> 907ca089946d2345c11b54f16e79680aec238d51
