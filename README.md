# document-qa-application
Python application demonstrating Retrieval-Augmented-Generation (RAG) using local models through Ollama.

It enables users to ask questions about the uploaded PDF documents using local LLMs and embedding models.

## Features:
1. Upload one or more PDFs
2. Automatically extract and chunk documents
3. Generate embeddings using Ollama models
4. Store embeddings using ChromaDB
5. Semantic similarity search
6. Context-aware response using RAG
7. Steamlit based web interface
8. Fully local execution (no cloud API required)

## Architecture

```mermaid
flowchart TD

PDF["PDF Files"] 
PL["PyPDFLoader -  Extract Text"]
TC["Text Chunking - RecursiveCharacter"]
OLE["Ollama Embeddings - nomic-embed-text"]
DB["ChromaDB - Vector Store"]
SS["Similarity Search - Top-K Retrieval"]
OLG["Llama 3.1 8B via Ollama"]
ET["Answer + Sources"]

PDF ---> PL ---> TC ---> OLE ---> DB ---> SS ---> OLG ---> ET
```

## Prerequisites
#### 1. Python 

Python 3.10 or later

        python --version       

#### 2. Ollama

Download from: 
        
        https://ollama.com/download

#### 3. Required Ollama Models

    1. Embedding Model
            
            ollama pull nomic-embed-text
    2. LLM 
            
            ollama pull llama3.1:8b

## Installation

#### 1. Clone repository 
    
    git clone https://github.com/bindurani22/document-qa-application.git

    cd document-qa-application

#### 2. Install required libraries

    pip install -r requirements.txt



## Configuration
Configuration is maintained in config.py.

#### 1. Default Models
    EMBEDDING_MODEL = "nomic-embed-text"

    LLM_MODEL = "llama3.1:8b"

#### 2. Chunking Parameters

    CHUNK_SIZE = 1000

    CHUNK_OVERLAP = 200

#### 3. Retrieval
    TOP_K = 3

## Running the application

#### 1. Start Ollama if it is not already running
    ollama serve

#### 2. Run Streamlit
    streamlit run app.py

#### 3. Application opens at:
    http://localhost:8501

## How to Use

#### Step 1: Upload Documents

![alt text](images/uploaddocument.png)

#### Step 2: Index Documents
![alt text](images/indexdocuments.png)

#### Step 3: Ask Questions
![alt text](images/askquestion.png)
#### Step 4: Review Sources
![alt text](images/RAGRespoonse.png)

## Tech Stack

|Component| Technology|
|---------|-----------|
|UI|Streamlit|
|LLM|Llama 3.1 8B|
|Embeddings|nomic-embed-text|
|Vector Database|ChromaDB|
|RAG Framework|LangChain|
|PDF Processing|PyPDF|
|Local Model Runtime|Ollama|
