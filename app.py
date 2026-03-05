import gradio as gr
import os
import time

from vector_store import LocalVectorStore
from llm_brain import QwenBrain
from ingest_all import ingest_pdf, ingest_docx, ingest_txt


# -------------------------
# CONFIG
# -------------------------
MAX_FILE_SIZE_MB = 10
os.makedirs("outputs", exist_ok=True)

store = LocalVectorStore()
brain = QwenBrain()


# -------------------------
# UTILITIES
# -------------------------

def validate_file(file_path):
    size_mb = os.path.getsize(file_path) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"File too large. Max allowed size is {MAX_FILE_SIZE_MB}MB."
        )


def get_stats():
    total_chunks = len(store.metadata_map)
    total_docs = len(set(chunk["document"] for chunk in store.metadata_map.values()))
    total_vectors = store.index.ntotal

    return f"""
### 📊 FinRAG Statistics
- **Total Documents:** {total_docs}
- **Total Chunks:** {total_chunks}
- **Total Vectors (FAISS):** {total_vectors}
"""


def get_document_list():
    docs = sorted(set(chunk["document"] for chunk in store.metadata_map.values()))
    return docs


# -------------------------
# INGESTION
# -------------------------

def ingest_document(file, progress=gr.Progress()):
    if file is None:
        return (
            "Please upload a file.",
            get_stats(),
            gr.update(choices=get_document_list())
        )

    file_path = file.name
    validate_file(file_path)

    start_time = time.time()

    progress(0.1, desc="Reading file...")

    if file_path.endswith(".pdf"):
        progress(0.3, desc="Extracting PDF text & tables...")
        chunks = ingest_pdf(file_path)

    elif file_path.endswith(".docx"):
        progress(0.3, desc="Extracting DOCX content...")
        chunks = ingest_docx(file_path)

    elif file_path.endswith(".txt"):
        progress(0.3, desc="Extracting TXT content...")
        chunks = ingest_txt(file_path)

    else:
        return (
            "Unsupported file type.",
            get_stats(),
            gr.update(choices=get_document_list())
        )

    if not chunks:
        return (
            "No content extracted.",
            get_stats(),
            gr.update(choices=get_document_list())
        )

    progress(0.7, desc="Embedding chunks...")
    store.add_processed_chunks(chunks)

    progress(1.0, desc="Ingestion complete.")

    duration = round(time.time() - start_time, 2)

    return (
        f"✅ Indexed {len(chunks)} chunks in {duration} seconds.",
        get_stats(),
        gr.update(choices=get_document_list())
    )


# -------------------------
# CHAT FUNCTION
# -------------------------

def rag_chat(user_message, history):
    if not user_message.strip():
        return "Please enter a question."

    context_chunks = store.search(user_message, top_k=6, threshold=1.1)

    if not context_chunks:
        return "No related data found in uploaded documents."

    context_text = ""
    sources = set()

    for chunk in context_chunks:
        context_text += f"\n---\n{chunk['content']}\n"
        sources.add(chunk["source_ref"])

    final_prompt = f"""
You are FinRAG, a strict financial assistant.
Answer ONLY using the provided context.

CONTEXT:
{context_text}

QUESTION:
{user_message}

ANSWER:
"""

    try:
        answer = brain.generate_answer(final_prompt)
    except Exception as e:
        return f"LLM Error: {str(e)}"

    source_list = "\n\n**Sources:** " + ", ".join(sorted(sources))

    return f"{answer}{source_list}"


# -------------------------
# DELETE DOCUMENT
# -------------------------

def delete_document(doc_name):
    if not doc_name:
        return (
            "Select a document to delete.",
            get_stats(),
            gr.update(choices=get_document_list())
        )

    msg = store.delete_document(doc_name)

    return (
        msg,
        get_stats(),
        gr.update(choices=get_document_list())
    )


# -------------------------
# UI
# -------------------------

with gr.Blocks(theme="soft") as demo:

    gr.Markdown("# 📊 FinRAG – Financial Retrieval Augmented Generation")

    gr.Markdown("""
⚠️ **Free CPU Demo Constraints**
- Max file size: 10MB  
- Upload one document at a time  
- Large financial reports may take 30–60 seconds
""")

    # -------------------------
    # Upload Section
    # -------------------------

    gr.Markdown("## 📂 Upload Financial Document")

    file_input = gr.File(
        file_types=[".pdf", ".docx", ".txt"],
        label="Upload Document"
    )

    ingest_button = gr.Button("Ingest Document")
    ingest_status = gr.Textbox(label="Ingestion Status")

    stats_panel = gr.Markdown(get_stats())

    # -------------------------
    # Chat Section
    # -------------------------

    gr.Markdown("## 💬 Ask Questions")

    chatbot = gr.ChatInterface(
        fn=rag_chat,
        title=None,
        description=None
    )

    # -------------------------
    # Delete Section
    # -------------------------

    gr.Markdown("## 🗑 Manage Documents")

    doc_dropdown = gr.Dropdown(
        choices=get_document_list(),
        label="Select Document to Delete"
    )

    delete_button = gr.Button("Delete Document")
    delete_status = gr.Textbox(label="Delete Status")

    # -------------------------
    # EVENT WIRING
    # -------------------------

    ingest_button.click(
        fn=ingest_document,
        inputs=file_input,
        outputs=[ingest_status, stats_panel, doc_dropdown]
    )

    delete_button.click(
        fn=delete_document,
        inputs=doc_dropdown,
        outputs=[delete_status, stats_panel, doc_dropdown]
    )

    demo.load(
        fn=get_document_list,
        outputs=doc_dropdown
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")