# 🦴 Physiotherapy Assistant Chatbot

**A Multimodal Retrieval-Augmented Generation (RAG) System for AI-Assisted Physiotherapy Exercise Recommendation**

## 📋 Overview

The Physiotherapy Assistant Chatbot is an intelligent clinical decision support system that provides personalized physiotherapy guidance using multimodal retrieval-augmented generation. It combines:

- **Text-based exercise protocols** from clinical databases
- **Visual demonstrations** with exercise images
- **Video instructions** for proper form and technique
- **AI-powered recommendations** using GPT-4o

The system analyzes patient symptoms and rehabilitation goals, retrieves clinically validated exercise material, and generates structured rehabilitation plans including:
- Step-by-step exercise instructions
- Dosage recommendations (frequency, repetitions, duration)
- Safety precautions and contraindications
- Supporting visual aids and video sources

### Key Features

✅ **Multimodal Retrieval** – Text, image, and video search aligned with clinical context  
✅ **Structured Output** – Consistent, clinical-grade exercise recommendations  
✅ **Session Management** – Maintain conversation history across chat sessions  
✅ **Image Generation** – Generate anatomical diagrams and exercise illustrations  
✅ **Safety-First Design** – Prioritizes clinically validated content  

---

## 🚀 Quick Start

### 1. Prerequisites

- **Python 3.12+**
- **OpenAI API Key** (for GPT-4o and embeddings)
- **pip** or **uv** (package manager)

### 2. Clone and Install

```bash
# Navigate to project directory
cd Physiotherapy_Assistant_Chatbot

# Install dependencies using pip
pip install -r requirements.txt

# OR using uv (faster)
uv sync
```

### 3. Configure Environment

Create a `.env` file in the project root:

```env
# OpenAI API Configuration
OPENAI_API_KEY=sk-your-openai-api-key-here

# Optional: LangSmith Tracing (for debugging)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=physiotherapy-assistant
LANGSMITH_ENDPOINT=https://api.smith.langchain.com

# Optional: Groq API (for alternative LLM)
GROQ_API_KEY=your-groq-api-key
```

### 4. Ingest Training Data (PDF Documents)

```bash
# Place your physiotherapy PDF documents in: data/pdf/

# Run ingestion pipeline
python ingest.py

# With custom data directory
python ingest.py --data-dir data/pdf

# Reset and re-ingest (clears existing vector database)
python ingest.py --reset
```

**Expected Output:**
```
2024-XX-XX XX:XX:XX [INFO] Loading PDFs from: data/pdf
2024-XX-XX XX:XX:XX [INFO] Loaded 150 page(s) from 15 PDF(s).
2024-XX-XX XX:XX:XX [INFO] Splitting documents into chunks (size=500, overlap=50)…
2024-XX-XX XX:XX:XX [INFO] Created 450 chunk(s).
2024-XX-XX XX:XX:XX [INFO] Building vector store in: db/chroma_db
2024-XX-XX XX:XX:XX [INFO] Successfully stored embeddings in ChromaDB.
```

---

## 🔧 Running the Application

### Terminal Setup

Open **two terminal windows/tabs**:

**Terminal 1: Backend (FastAPI)**  
**Terminal 2: Frontend (Streamlit)**

---

### Option A: Backend Only (API Testing)

#### Terminal 1 - Start FastAPI Server

```bash
# Using Python directly
python -m uvicorn main:app --reload --port 8000

# OR explicitly
uvicorn main:app --reload --port 8000
```

**Expected Output:**
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete
```

#### Test the API

```bash
# Health check
curl http://localhost:8000/health

# Test chat endpoint
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "session_id": "test-session",
    "message": "I have lower back pain after sitting for long periods",
    "generate_image": false
  }'
```

**API Documentation:**
- **Interactive Docs:** http://localhost:8000/docs
- **Alternative Docs:** http://localhost:8000/redoc

---

### Option B: Full Stack (Backend + Frontend UI)

#### Terminal 1 - Start Backend

```bash
python -m uvicorn main:app --reload --port 8000
```

Wait for the server to be ready:
```
INFO:     Application startup complete
```

#### Terminal 2 - Start Frontend

```bash
streamlit run app.py
```

**Expected Output:**
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

#### Access the UI

Open your browser and navigate to:
- **Frontend:** http://localhost:8501
- **API Docs:** http://localhost:8000/docs

---

## 📁 Project Structure

```
Physiotherapy_Assistant_Chatbot/
├── app.py                      # Streamlit frontend UI
├── main.py                     # FastAPI backend server
├── ingest.py                   # Data ingestion pipeline
├── data/
│   └── pdf/                    # Place physiotherapy PDFs here
├── db/
│   └── chroma_db/              # Vector database (auto-created)
│       ├── chroma.sqlite3      # Persistent store
│       └── [collection-dirs]/   # Embedded vectors
├── generated_images/           # AI-generated diagrams
├── notebook/                   # Jupyter notebooks for exploration
├── requirements.txt            # Python dependencies
├── pyproject.toml              # Project metadata (uv/poetry)
├── .env                        # Environment variables (create this)
└── README.md                   # This file
```

---

## 🔌 API Endpoints

### 1. Chat Endpoint

**POST** `/chat`

Create a new chat message and get a structured response.

**Request Body:**
```json
{
  "session_id": "unique-session-id",
  "message": "I have knee pain when climbing stairs",
  "generate_image": false
}
```

**Response Body:**
```json
{
  "session_id": "unique-session-id",
  "response": {
    "answer": "Based on your symptoms, here are recommended exercises...",
    "exercises": [
      {
        "name": "Quadriceps Strengthening",
        "steps": ["Step 1...", "Step 2..."],
        "dosage": {"reps": 15, "sets": 3, "frequency": "3x per week"},
        "precautions": ["Avoid full knee extension", "Stop if pain increases"]
      }
    ],
    "red_flags": ["Severe swelling", "Unable to bear weight"],
    "citations": [
      {"source": "physio_guide_001.pdf", "page": 42}
    ]
  }
}
```

### 2. Generate Image Endpoint

**POST** `/chat/image`

Generate a diagram or illustration for the last query in a session.

**Request Body:**
```json
{
  "session_id": "unique-session-id"
}
```

**Response:**
```json
{
  "session_id": "unique-session-id",
  "image_path": "generated_images/diagram_2024_12_15_143022.png"
}
```

### 3. Session History

**GET** `/sessions/{session_id}/history`

Retrieve full conversation history for a session.

**Response:**
```json
{
  "session_id": "unique-session-id",
  "messages": [
    {
      "type": "human",
      "content": "I have lower back pain"
    },
    {
      "type": "ai",
      "content": "{...structured response...}"
    }
  ]
}
```

### 4. Delete Session

**DELETE** `/sessions/{session_id}`

Clear or reset a session.

**Response:**
```json
{
  "message": "Session cleared successfully",
  "session_id": "unique-session-id"
}
```

### 5. Health Check

**GET** `/health`

Verify the API is running.

**Response:**
```json
{
  "status": "ok"
}
```

---

## 💬 Using the Streamlit Frontend

### Key Features

1. **Session Management**
   - Create multiple named chat sessions in the sidebar
   - Switch between sessions seamlessly
   - Delete sessions when no longer needed

2. **Chat Interface**
   - Type natural language descriptions of symptoms
   - Get structured, clinical-grade recommendations
   - View step-by-step exercise instructions
   - See safety precautions and contraindications

3. **Image Generation**
   - Auto-detect image requests (keywords: "show", "diagram", "draw", etc.)
   - Manually request diagrams for exercises
   - View inline anatomical illustrations

4. **Response Formatting**
   - Structured exercise recommendations
   - Dosage specifications
   - Clinical citations with sources
   - Red flags and safety warnings

### Example Usage

1. **Open the app:** http://localhost:8501
2. **Create a session:** Enter a name (e.g., "Patient ABC - Jan 2024")
3. **Ask a question:**
   ```
   I have mild knee pain when going up stairs. 
   What exercises can help strengthen my quadriceps?
   ```
4. **Get recommendations:** View structured exercises with instructions
5. **Request visualization:** Type "Show me a diagram of this exercise"
6. **Review citations:** Check sources for recommendations

---

## 🛠️ Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'langchain'`

**Solution:**
```bash
# Reinstall dependencies
pip install -r requirements.txt

# OR with uv
uv sync
```

### Issue: `OPENAI_API_KEY not set`

**Solution:**
1. Create `.env` file in project root
2. Add: `OPENAI_API_KEY=sk-...`
3. Restart the application

### Issue: `ChromaDB Collection Not Found`

**Solution:**
```bash
# Re-ingest the PDFs
python ingest.py --reset
```

### Issue: `Connection Error: http://localhost:8000`

**Solution:**
1. Verify backend is running: `python -m uvicorn main:app --reload --port 8000`
2. Check if port 8000 is available: `netstat -ano | findstr :8000` (Windows) or `lsof -i :8000` (Mac/Linux)
3. Change port if needed: `uvicorn main:app --port 8001`

### Issue: Streamlit Not Connecting to Backend

**Solution:**
```bash
# Verify backend is fully started before launching Streamlit
# Wait for: "Application startup complete"
# Then in new terminal: streamlit run app.py
```

### Issue: Slow Ingestion or Embedding Generation

**Solution:**
- Large PDFs take time; this is normal
- Monitor progress in logs
- Consider chunking PDFs into smaller files
- Use `python ingest.py` without `--reset` to avoid re-processing

### Issue: Out of Memory During Ingestion

**Solution:**
```bash
# Process PDFs in batches
# Split data/pdf/ into smaller subfolders
# Ingest each batch separately with different collection names
```

---

## 📊 Performance Metrics

Based on the research paper attached to this project:

| Metric | Text-Only | Multimodal | Improvement |
|--------|-----------|-----------|------------|
| Precision@5 (P@5) | 0.67 | 0.91 | +35.8% |
| Precision@10 (P@10) | 0.58 | 0.85 | +46.6% |
| Mean Average Precision (mAP) | 0.62 | 0.88 | +41.9% |
| **Expert Rating - Clarity** | 2.5/5 | 4.3/5 | +72% |
| **Expert Rating - Safety** | 3.4/5 | 4.6/5 | +35% |

---

## 📚 Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     User Interaction                         │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Streamlit Web UI (app.py)                           │   │
│  │  • Session management                                │   │
│  │  • Chat interface                                    │   │
│  │  • Image display                                     │   │
│  └──────────────────────────────────────────────────────┘   │
└──────────────────────────┬──────────────────────────────────┘
                           │ HTTP Requests
┌──────────────────────────▼──────────────────────────────────┐
│                    FastAPI Backend (main.py)                │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  RAG Pipeline:                                       │   │
│  │  1. RETRIEVAL    → Query ChromaDB for context       │   │
│  │  2. AUGMENTATION → Format with citations            │   │
│  │  3. GENERATION   → Call GPT-4o for response         │   │
│  └──────────────────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Session Management                                 │   │
│  │  • In-memory session store                          │   │
│  │  • LangChain message history                        │   │
│  └──────────────────────────────────────────────────────┘   │
└──────┬──────────────────────────────────────┬────────────────┘
       │                                      │
       │ Vector Search                        │ API Calls
       │                                      │
   ┌───▼──────────────┐           ┌──────────▼─────────┐
   │   ChromaDB       │           │  OpenAI Services   │
   │  Vector Store    │           │  • GPT-4o          │
   │                  │           │  • DALL-E 3        │
   │ • Embeddings     │           │  • Embeddings      │
   │ • Chunks         │           └────────────────────┘
   │ • Metadata       │
   └──────────────────┘

┌─────────────────────────────────────────────────────────────┐
│              Data Pipeline (ingest.py)                      │
│  PDF Loading → Chunking → Embeddings → ChromaDB Storage    │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔐 Security & Privacy

- **API Keys:** Store in `.env` (never commit to Git)
- **Session Data:** Stored in-memory; cleared on application restart
- **No Data Persistence:** Chat history not saved to disk
- **Clinical Disclaimer:** System is for decision support only, not diagnosis

---

## 📖 Documentation

- **FastAPI Docs:** http://localhost:8000/docs (when backend is running)
- **Research Paper:** See `Multimodal_Retrieval-Prasath.doc` in project root
- **LangChain Docs:** https://python.langchain.com/docs/
- **ChromaDB Docs:** https://docs.trychroma.com/

---

## 🤝 Contributing

1. Create a feature branch
2. Make your changes
3. Test with both backend and frontend
4. Submit a pull request

---

## 📝 License

This project is part of the SRM Institute of Science & Technology major project.

---

## ✅ Verification Checklist

Before considering the setup complete:

- [ ] `.env` file created with `OPENAI_API_KEY`
- [ ] PDFs placed in `data/pdf/`
- [ ] `python ingest.py` completed successfully
- [ ] Backend starts without errors: `uvicorn main:app --reload --port 8000`
- [ ] Frontend starts without errors: `streamlit run app.py`
- [ ] Can access http://localhost:8000/docs (API docs)
- [ ] Can access http://localhost:8501 (Streamlit UI)
- [ ] Test chat endpoint works and returns structured response
- [ ] Can create and manage sessions

---

## 📞 Support

For issues or questions:
1. Check the **Troubleshooting** section above
2. Review logs in both terminal windows
3. Verify all prerequisites are installed
4. Ensure `.env` is properly configured

---

**Last Updated:** May 2026  
**Version:** 0.1.0
