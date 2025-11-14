# AmbedkarGPT-Intern-Task

A minimal Retrieval-Augmented-Generation (RAG) prototype for the Kalpit AI Intern assignment.

## What it does
- Loads the provided `speech.txt` (excerpt from Dr. B.R. Ambedkar).
- Splits the text into chunks, generates embeddings, stores them in a local Chroma DB.
- Retrieves relevant chunks for user questions and generates answers with LLM (Ollama Mistral 7B).

## Requirements
- Python 3.8+
- Ollama installed and `mistral` model pulled locally.
- Internet only required to download embeddings models the first time (HuggingFace).

## Quick install & run

1. Clone / download repository.
2. Create virtual env & activate:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
