<div align="center">

# LLM & RAG 

### Question Answering over a University PDF using Retrieval-Augmented Generation

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/🤗_Transformers-4.52.4-FFD21E)
![FAISS](https://img.shields.io/badge/FAISS-vector_search-0467DF)
![Kaggle](https://img.shields.io/badge/Runs_on-Kaggle_GPU-20BEFF?logo=kaggle&logoColor=white)

[**▶ Open the Notebook on Kaggle**](https://www.kaggle.com/code/momenyousrix/lab2rag)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [How It Works](#-how-it-works)
- [Tech Stack](#-tech-stack)
- [Quick Start](#-quick-start)
- [Notebook Structure](#-notebook-structure)
- [The `ask()` Function](#-the-ask-function)
- [Results](#-results)
- [Lessons Learned](#-lessons-learned)
- [Limitations & Future Work](#-limitations--future-work)
- [Troubleshooting](#-troubleshooting)

---

## 📌 Overview

A plain LLM answers from what it memorized during training, so on a private or unknown topic it **guesses**. This project builds a small **RAG** system that answers questions about **Tips Hindawi University** using *only* the content of a PDF document.

| | |
|---|---|
| **Knowledge base** | `Tips Hindawi University Info.pdf` |
| **Kaggle dataset** | `momenyousrix/tips-hindawi-university` |
| **Goal** | Grounded answers with no invented facts |

---

## 🔍 How It Works

```mermaid
flowchart LR
    A[PDF] --> B[Extract text]
    B --> C[Chunks]
    C --> D[Embeddings]
    D --> E[(FAISS index)]
    Q[Question] --> F[Question embedding]
    F --> G{Similarity search}
    E --> G
    G --> H[Top chunks]
    H --> I[Prompt: chunks + question]
    Q --> I
    I --> J[Mistral-Nemo]
    J --> K[Grounded answer]
```

1. **Retrieve:** find the PDF chunks closest in meaning to the question.
2. **Augment:** put those chunks and the question into one prompt.
3. **Generate:** the LLM answers from the provided text instead of its memory.

---

## 🛠 Tech Stack

| Component | Tool |
|---|---|
| PDF parsing | `PyPDF2` |
| Chunking | Sliding window: **120 words**, **30 overlap** |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dims) |
| Vector search | `FAISS` · `IndexFlatL2` |
| Generator | `mistralai/Mistral-Nemo-Instruct-2407` (float16) |
| Pinned version | `transformers==4.52.4` |

---

## 🚀 Quick Start

### On Kaggle

1. **Add the data:** upload the PDF as a dataset, or attach `momenyousrix/tips-hindawi-university` with **Add Input**.
2. **Settings:** turn on a **GPU** (T4 x2 recommended) and set **Internet → On**.
3. **Set the path:** update `pdf_path` in the knowledge-base cell (keep it inside quotes).
4. **Run All.** Loading the model takes a couple of minutes.

```python
pdf_path = "/kaggle/input/datasets/momenyousrix/tips-hindawi-university/Tips Hindawi University Info.pdf"
```

### Dependencies

```bash
pip install transformers==4.52.4 sentence-transformers PyPDF2 faiss-cpu
```

> **Note:** Mistral-Nemo (12B) needs roughly 24 GB of GPU memory in float16, so use **T4 x2**. On a single GPU, switch to a smaller instruct model.

---

## 🧱 Notebook Structure

| # | Cell | Purpose |
|:-:|---|---|
| 1 | Install | `transformers`, `sentence-transformers`, `PyPDF2`, `faiss-cpu` |
| 2 | Imports | Loads the libraries |
| 3 | Load LLM | Downloads the tokenizer and Mistral-Nemo |
| 4 | Helper functions | `extract_text_from_pdf` · `chunk_text` · `embed_chunks` · `create_faiss_index` · `search_index` |
| 5 | Knowledge base | Reads the PDF → 7 chunks → embeddings → FAISS index |
| 6 | `ask()` | Retrieval + prompt building + generation |
| 7 | Questions | Runs the four evaluation questions |

---

## 💬 The `ask()` Function

```python
def ask(question, k=4):
    top_chunks = search_index(question, model_embeddings, index, chunks, k=k)
    context = "\n\n".join(f"[Excerpt {i}] {c}" for i, c in enumerate(top_chunks, 1))

    prompt = (
        "You are answering questions about a university using only the document excerpts below.\n\n"
        f"Document excerpts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Write a short answer (1-3 sentences) based only on the excerpts. "
        "If the excerpts only partly answer the question, state what they say "
        "and mention what is not specified. "
        "If the excerpts contain nothing about the topic, say that the document does not mention it."
    )
    messages = [{"role": "user", "content": prompt}]

    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)

    out = model.generate(**inputs, max_new_tokens=200, do_sample=False,
                         pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
```

**Design choices**

- 🧩 **Chat template:** an instruct model needs its expected format, or it continues the text instead of answering.
- 🎯 **Greedy decoding (`do_sample=False`):** deterministic, factual answers.
- ✂️ **Prompt stripping:** `generate` returns prompt + answer, so only the new tokens are decoded.
- 📚 **Numbered excerpts:** makes it easier to see what the answer was based on.

---

## 📊 Results

| # | Question | System answer | Matches the PDF? |
|:-:|---|---|:-:|
| 1 | Where is Tips Hindawi University located? | Capital city of an unspecified country in the Middle East | ✅ |
| 2 | Does the university offer online programs? | The document does not mention it | ✅ |
| 3 | Is there financial aid for international students? | The document does not mention aid specifically for international students | ⚠️ Partial |
| 4 | What languages are used for instruction? | The document does not mention it | ✅ |

**Notes**

- Several "not mentioned" answers are **correct on purpose**: the information is not in the PDF, and the system says so instead of inventing it.
- Question 3 is partial: the PDF lists general scholarships (Merit, Need-Based, Research Fellowships) but never says they apply to international students.

---

## 🧠 Lessons Learned

| Attempt | Prompt style | Outcome |
|:-:|---|---|
| 1 | Raw text prompt, no chat template | ❌ Model continued the document and **hallucinated** a location that is not in the PDF |
| 2 | Strict rule with a hard-coded refusal sentence | ❌ Model refused **every** question, even answerable ones |
| 3 | Excerpts first, then question, then flexible rules | ✅ Grounded answers, no invented facts |

> **Takeaway:** RAG quality depends on prompt design as much as on retrieval.

---

## 🔭 Limitations & Future Work

- [ ] **Smarter chunking:** sentence- or section-aware splitting so facts do not straddle two chunks.
- [ ] **Cosine similarity:** normalized embeddings with `IndexFlatIP` instead of L2.
- [ ] **Reranking:** needed once the knowledge base grows beyond a few chunks.
- [ ] **Scanned PDFs:** add OCR, since `PyPDF2` only reads real text.
- [ ] **Answer verification:** automatically check that each answer is supported by the retrieved chunks.
- [ ] **Source display:** return the excerpts used alongside each answer.

---

## 🩺 Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `SyntaxError: invalid decimal literal` | A path or URL was placed inside the function definition | Keep `def extract_text_from_pdf(pdf_path):` unchanged and pass the quoted path when calling it |
| `NameError: name 'chunk_text' is not defined` | The cell defining the function was not run | Run cells in order, or use **Run All** |
| `IndentationError: expected an indented block` | Extra spaces before `def` after copy-pasting | Start `def` at column 0 |
| Model refuses every question | Prompt forces a fixed refusal sentence | Use the flexible prompt in [`ask()`](#-the-ask-function) |

---

<div align="center">

Built as part of a RAG lab · Notebook by **momenyousrix** on Kaggle

</div>
