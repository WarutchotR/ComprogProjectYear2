# RAG PDF Chat Application

A full-stack RAG (Retrieval-Augmented Generation) application for uploading PDF documents and interacting with them through an AI-powered chat interface.

## System Architecture

The project consists of two primary components:

- **Frontend (`rag-pdf-chat/`)**: Next.js 14 application with React PDF viewer, Tailwind CSS, and TypeScript.
- **Backend (`backend/`)**: FastAPI application providing document processing, hybrid vector/keyword search (FAISS + BM25), and LLM integration.

```
ComprogProjectYear2/
├── backend/                  # FastAPI Backend API
│   ├── core/                 # RAG, LLM, and PDF Processor core modules
│   ├── main.py               # API routes & entry point
│   └── requirements.txt      # Python dependencies
├── rag-pdf-chat/             # Next.js 14 Frontend Application
│   ├── src/                  # App components & pages
│   └── package.json          # Frontend dependencies
├── data/                     # Local data & index storage
└── README.md                 # Project Documentation
```

## Quick Start

### 1. Backend Setup

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
```

Configure `TYPHOON_API_KEY` in `backend/.env`.

Run the backend server:

```bash
python main.py
```

The API will run at `http://localhost:8000`.

### 2. Frontend Setup

```bash
cd rag-pdf-chat
npm install
npm run dev
```

The frontend will run at `http://localhost:3000`.

## API Documentation

- `POST /api/process-pdf`: Upload and index PDF files.
- `POST /api/chat`: Submit query for RAG retrieval and answer generation.
- `GET /api/health`: Health check status endpoint.
