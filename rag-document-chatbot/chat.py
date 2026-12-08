"""Step 2: ask a question -> find similar chunks -> let the LLM answer from them."""
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

import config

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions using ONLY the context below. "
     "If the answer is not in the context, say \"I don't know based on the documents.\" "
     "Keep answers short and clear.\n\nContext:\n{context}"),
    ("human", "{question}"),
])


def load_database(embeddings):
    return Chroma(
        collection_name=config.COLLECTION,
        persist_directory=config.DB_DIR,
        embedding_function=embeddings,
    )


def format_context(documents):
    return "\n\n".join(d.page_content for d in documents)


def format_sources(documents):
    names = []
    for d in documents:
        name = d.metadata["source"]
        if "page" in d.metadata:
            name += f" (page {d.metadata['page']})"
        if name not in names:
            names.append(name)
    return ", ".join(names)


def answer_question(question, database, llm):
    documents = database.similarity_search(question, k=config.TOP_K)  # Retrieval
    chain = PROMPT | llm | StrOutputParser()                          # Augment + Generate
    answer = chain.invoke({"context": format_context(documents), "question": question})
    return answer, format_sources(documents)


def main():
    if not Path(config.DB_DIR).exists():
        print("Database not found. Run  python ingest.py  first.")
        return
    database = load_database(GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL))
    llm = ChatGoogleGenerativeAI(model=config.CHAT_MODEL)

    print("Ask about your documents. Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        answer, sources = answer_question(question, database, llm)
        print(f"\nBot: {answer}\nSources: {sources}")


if __name__ == "__main__":
    main()
