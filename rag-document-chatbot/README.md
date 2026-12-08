# RAG Document Chatbot

Ask questions about your own PDF and text files. Built with Python, LangChain,
Google Gemini (free tier) and ChromaDB. Answers come only from your documents and show their sources.

## How it works
1. `ingest.py`: documents -> chunks -> embeddings -> ChromaDB
2. `chat.py`: question -> top 3 similar chunks -> LLM -> answer + sources

## Setup
    python -m venv .venv
    .venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt

Copy `.env.example` to `.env`, add your free Gemini API key, then:

    python ingest.py
    python chat.py

## Example questions (sample file)
- How many paid leave days do I get?
- What is the notice period after probation?
- Who is the CEO?  (should say it doesn't know)
