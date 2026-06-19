# Architecture Overview

This project implements a persona-adaptive customer support agent using a retrieval-augmented-generation (RAG) architecture.

## Components

- `src/classifier.py`: Detects the customer persona from the incoming message.
- `src/rag_pipeline.py`: Loads knowledge base documents, chunks text, generates embeddings, and retrieves the most relevant content.
- `src/generator.py`: Generates a persona-aware response grounded in retrieved documents.
- `src/escalator.py`: Checks escalation conditions and produces a handoff summary.
- `app.py`: CLI interface for interactive user conversations.
- `streamlit_app.py`: Streamlit web UI for interactive chat-style support.

## Data Flow

1. User submits a message through CLI or Streamlit.
2. The classifier detects the persona.
3. The RAG pipeline retrieves relevant KB chunks.
4. The response generator composes an answer using only retrieved content.
5. The escalator evaluates whether the conversation should be handed off.

## Knowledge Base

- The `data/` directory stores support articles in Markdown, text, and PDF formats.
- Embeddings are generated from chunks and stored in ChromaDB when available.
- The system falls back to an in-memory vector store if ChromaDB is unavailable.

## Escalation

The escalation logic considers:

- retrieval confidence
- absence of relevant documents
- sensitive topics such as billing and account issues
- inability to answer with grounded content

A structured handoff summary is generated for human support agents when escalation occurs.
