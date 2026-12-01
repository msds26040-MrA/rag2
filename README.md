# Approach 1: Vector (Semantic) RAG

A simple Retrieval-Augmented Generation system that finds relevant text by **meaning** using embeddings and a FAISS vector index, then asks the **Groq API** (Llama model) to answer from that text.

## How it works
| Step | What happens | Tool |
|---|---|---|
| 1. Load | Reads every `.txt` / `.pdf` file in `docs/` | `pypdf`, Python |
| 2. Chunk | Splits text into 150-word chunks with 30-word overlap | Python |
| 3. Embed + Index | Converts each chunk to a vector and stores it in an index | `sentence-transformers` (all-MiniLM-L6-v2), `FAISS` |
| 4. Retrieve | Embeds the question and finds the 3 most similar chunks | FAISS cosine similarity |
| 5. Generate | Sends question + retrieved chunks to the LLM, which answers only from them | Groq API |

```
Documents -> Chunks -> Embeddings -> FAISS index
                                          |
Question -> Embedding -> Top-3 chunks -> Prompt -> Groq LLM -> Answer
```

## Project structure
```
rag-vector-search/
├── docs/              <- put your data files here (.txt or .pdf)
├── screenshots/       <- put screenshots of sample runs here
├── rag.py             <- main code
├── requirements.txt   <- dependencies
├── .env.example       <- template for the API key
├── .env               <- YOUR key (you create this; not uploaded to GitHub)
└── README.md
```

## Setup
1. Clone the repo and open a terminal in the folder.
2. (Optional) create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Mac/Linux
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Get a free API key from https://console.groq.com
5. Copy `.env.example` to `.env` and paste your key:
   ```
   GROQ_API_KEY=your_real_key
   ```
6. Put your documents in the `docs/` folder.

## Run
```
python rag.py
```
Then type questions. The program prints the retrieved chunks (with similarity scores) and the final answer, so you can see the full pipeline.

## Dependencies
groq, python-dotenv, pypdf, sentence-transformers, faiss-cpu, numpy

## Dataset
Describe your document collection here (topic, source, number of files).

## Sample questions and output
Add screenshots from `screenshots/` here, including one question that is not in the documents to show the model answers "I don't know".

## Strengths and limitations
- Strength: understands paraphrased questions (e.g. "biggest planet" matches "largest planet").
- Limitation: can miss exact names, codes, or numbers; needs an embedding model.
