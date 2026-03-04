# 📊 FinRAG – Financial Document Retrieval Augmented Generation

FinRAG is a **lightweight Retrieval-Augmented Generation (RAG) system for analyzing financial documents** such as annual reports, financial statements, and company filings.

The system allows users to **upload financial documents and ask natural language questions**, while ensuring answers are grounded in the document context.

This project is designed to run on **low-resource environments (CPU-only)** such as **HuggingFace Spaces**, while still providing strong retrieval and reasoning capabilities.

---

# 🚀 Demo

HuggingFace Space:
https://huggingface.co/spaces/cds006/FinRAG

---

# 🧠 Key Features

### 📄 Multi-format Document Support

Upload and analyze:

* PDF
* DOCX
* TXT

---

### 🔎 Hybrid Retrieval (Better Search)

FinRAG combines two retrieval strategies:

1. **Vector Search**

   * Semantic understanding using embeddings
2. **BM25 Keyword Search**

   * Exact term matching

Hybrid retrieval improves document recall compared to using a single method.

---

### 🧾 Financial Table Extraction

Financial reports contain many **tables and numerical sections**.

FinRAG extracts tables using:

* **Docling**
* **Camelot (fallback)**

To improve performance, the system first detects **numeric-heavy pages** before attempting table extraction.

---

### 🧩 Smart Chunking

Documents are processed using **sliding-window chunking**:

* Chunk size: **400 tokens**
* Overlap: **80 tokens**

This preserves context across sections of long documents.

---

### 🔁 Query Expansion

To improve retrieval accuracy, common financial terms are expanded automatically.

Example:

```
revenue → sales
profit → earnings
margin → operating margin
growth → increase
```

This improves document search without requiring additional models.

---

### 💬 Evidence-Based Answers

FinRAG instructs the model to:

* Use **only retrieved document context**
* Provide **evidence before the answer**
* Avoid hallucinations

Example output:

```
Evidence:
- Revenue increased by 12% in FY2023
- Operating margin improved from 18% to 21%

Answer:
The company's revenue grew significantly in FY2023, supported by improved operating margins.
```

---

### ⚡ Streaming Responses

The system streams tokens during generation using **Transformers streaming**, which:

* reduces perceived latency
* improves user experience

---

### 📊 Document Management

The UI allows users to:

* upload financial reports
* view ingestion statistics
* delete indexed documents
* ask contextual questions

---

# 🏗️ System Architecture

```
Document Upload
      │
      ▼
Document Processing
(PDF / DOCX / TXT)
      │
      ▼
Chunking
(sliding window)
      │
      ▼
Embedding
(BGE Base)
      │
      ▼
Vector Database
FAISS + BM25
      │
      ▼
Hybrid Retrieval
      │
      ▼
Context Assembly
      │
      ▼
LLM Generation
(Qwen2.5-1.5B)
      │
      ▼
Streaming Answer
```

---

# 🛠️ Tech Stack

### Language

* Python

### Machine Learning

* Transformers
* Sentence Transformers

### Retrieval

* FAISS
* BM25

### Models

* **Embedding Model:** `BAAI/bge-base-en-v1.5`
* **LLM:** `Qwen/Qwen2.5-1.5B-Instruct`

### Document Processing

* PyMuPDF
* python-docx
* Docling
* Camelot

### Interface

* Gradio

### Deployment

* HuggingFace Spaces

---

# 📂 Project Structure

```
FinRAG
│
├── app.py                # Gradio UI and main pipeline
├── vector_store.py       # FAISS + BM25 hybrid retrieval
├── ingest_all.py         # Document ingestion and processing
├── llm_brain.py          # LLM wrapper and streaming generation
├── requirements.txt
├── apt.txt
└── README.md
```

---

# ⚙️ Installation (Local Setup)

Clone the repository:

```
git clone https://github.com/YOUR_USERNAME/FinRAG.git
cd FinRAG
```

Install dependencies:

```
pip install -r requirements.txt
```

Run the application:

```
python app.py
```

The app will start locally and open a Gradio interface.

---

# ⚠️ HuggingFace Space Constraints

This demo is optimized for **CPU environments**, so some constraints apply:

* Maximum file size: **10MB**
* Upload documents one at a time
* Large financial reports may take **30–60 seconds to process**

---

# 📊 Example Use Cases

FinRAG can help analyze:

* annual reports
* financial statements
* earnings reports
* investment reports
* company filings

Example questions:

```
What was the company's revenue growth in 2023?
What does the report say about operating margins?
How did net income change compared to last year?
Summarize the key financial performance highlights.
```

---

# 👨‍💻 Author
Devinder Solanki

Project focus:

* Retrieval-Augmented Generation
* Document AI
* Financial NLP
* Efficient LLM systems for low-resource environments

---

# ⭐ Acknowledgements

This project uses several open-source tools and models:

* HuggingFace Transformers
* FAISS
* Sentence Transformers
* Gradio
* Qwen LLM
