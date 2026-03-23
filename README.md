# 🌾 AgriSarthi AI — Smart Crop Doctor & Advisory Platform

Production-grade, fully dynamic AI system for Indian farmers.
Detects crop diseases from images and delivers multilingual pesticide advisories
with dosage, spray calendar, and yield impact — powered by CNN + RAG + LLM.

---

## 🏗️ Architecture

```
Farmer (Next.js)
      ↓
FastAPI Gateway  (auth · rate-limit · language-detect · routing)
      ↓
┌─────────────────────────────────────────────────┐
│  AI Layer                                       │
│  Layer 3: Image Analysis  (CNN + quality gate)  │
│  Layer 2: RAG Retrieval   (BM25 + FAISS + BGE)  │
│  Layer 1: LLM Advisory    (Groq llama-3.3-70b)  │
└─────────────────────────────────────────────────┘
      ↓
FAISS / Pinecone Vector DB
      ↓
Knowledge Base (PDF + JSON crop data)
```

**Key invariant:** Zero hardcoded crop/disease/product names in any prompt or code.
All agri-domain data lives exclusively in the knowledge base, resolved at query time.

---

## ⚡ Quick Start

      python -m venv venv
      venv\Scripts\activate

### 1. Clone & configure

```bash
git clone <repo>
cd agrisarthi

# Backend
cp backend/.env.example backend/.env
# → Add your GROQ_API_KEY to backend/.env

# Frontend
cp frontend/.env.example frontend/.env.local
```

### 2. Ingest sample knowledge base

```bash
pip install -r backend/requirements.txt

 cd C:\Users\parth\Downloads\agrisarthi\agrisarthi

 Remove-Item backend\data\faiss_index -ErrorAction SilentlyContinue
 Remove-Item backend\data\faiss_index_meta.pkl -ErrorAction SilentlyContinue

 python scripts/ingest_kb.py --dir backend/data/knowledge_base --language en

python scripts/ingest_kb.py --dir backend/data/knowledge_base --language en
```

cd C:\Users\parth\Downloads\agrisarthi\agrisarthi\frontend

> > npm run dev

### 3. Start development servers

```bash
chmod +x scripts/dev_start.sh
./scripts/dev_start.sh
```

| Service     | URL                        |
| ----------- | -------------------------- |
| Frontend    | http://localhost:3000      |
| Backend API | http://localhost:8000      |
| API Docs    | http://localhost:8000/docs |

### 4. Docker (production)

```bash
# Add secrets to environment
export GROQ_API_KEY=your_key
export SECRET_KEY=your_secret
export POSTGRES_PASSWORD=your_db_pass

docker-compose up --build
```

---

## 📁 Project Structure

```
agrisarthi/
├── backend/
│   ├── app/
│   │   ├── main.py                    # FastAPI app entry point
│   │   ├── core/
│   │   │   ├── config.py              # All settings from .env
│   │   │   ├── exceptions.py          # Custom exceptions
│   │   │   └── logger.py              # Structured JSON logging
│   │   ├── api/v1/
│   │   │   ├── router.py              # Route aggregator
│   │   │   └── endpoints/
│   │   │       ├── diagnose.py        # POST /api/v1/diagnose
│   │   │       ├── admin.py           # KB ingestion endpoints
│   │   │       └── health.py          # Health check
│   │   ├── schemas/
│   │   │   └── schemas.py             # All Pydantic models
│   │   └── services/
│   │       ├── image/
│   │       │   └── image_analysis_service.py  # Layer 3: CNN interpreter
│   │       ├── rag/
│   │       │   ├── vector_store.py    # FAISS + Pinecone abstraction
│   │       │   ├── rag_service.py     # Layer 2: RAG retrieval
│   │       │   ├── ingestion_service.py # Layer 4: KB ingestion
│   │       │   └── chunk_scorer.py    # Dynamic chunk scoring + BM25 + reranker
│   │       └── ai/
│   │           ├── pipeline.py        # Pipeline orchestrator (L3→L2→L1)
│   │           ├── llm_service.py     # Layer 1: Groq/OpenAI LLM
│   │           └── prompts.py         # Dynamic prompt builder (zero hardcoded values)
│   ├── data/knowledge_base/
│   │   └── sample_kb.json             # Sample KB — replace with real data
│   ├── tests/
│   │   ├── unit/
│   │   │   ├── test_image_analysis.py
│   │   │   └── test_chunk_scorer.py
│   │   └── integration/
│   │       └── test_pipeline.py
│   ├── requirements.txt
│   ├── pytest.ini
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── types/index.ts             # TypeScript API types
│   │   ├── utils/api.ts               # Axios API client
│   │   ├── utils/cn.ts                # Tailwind utility
│   │   ├── store/diagnosisStore.ts    # Zustand global state
│   │   ├── hooks/useDiagnosis.ts      # Main logic hook
│   │   ├── components/diagnosis/
│   │   │   ├── DiagnosisForm.tsx      # Upload + query form
│   │   │   ├── DiagnosisResult.tsx    # Advisory display
│   │   │   └── ImageUploader.tsx      # Drag-drop image upload
│   │   └── pages/
│   │       ├── _app.tsx
│   │       └── index.tsx              # Main page
│   ├── package.json
│   ├── tsconfig.json
│   ├── tailwind.config.js
│   ├── next.config.js
│   └── .env.example
├── docker/
│   ├── Dockerfile.backend
│   └── Dockerfile.frontend
├── scripts/
│   ├── ingest_kb.py                   # CLI KB ingestion tool
│   └── dev_start.sh                   # Dev startup script
└── docker-compose.yml
```

---

## 🔑 Environment Variables

### Backend (`backend/.env`)

| Variable           | Required    | Description                     |
| ------------------ | ----------- | ------------------------------- |
| `SECRET_KEY`       | ✅          | App secret key                  |
| `GROQ_API_KEY`     | ✅          | Groq API key for Llama-3.3-70b  |
| `VECTOR_DB_TYPE`   | —           | `faiss` (default) or `pinecone` |
| `PINECONE_API_KEY` | If pinecone | Pinecone API key                |
| `EMBEDDING_MODEL`  | —           | BGE model name                  |
| `CNN_MODEL_PATH`   | —           | Path to .pt model file          |
| `DATABASE_URL`     | —           | PostgreSQL connection string    |

### Frontend (`frontend/.env.local`)

| Variable              | Description      |
| --------------------- | ---------------- |
| `NEXT_PUBLIC_API_URL` | Backend base URL |

---

## 🧠 Adding Your Knowledge Base

The system is **fully dynamic** — add any crop/disease/product by adding JSON chunks:

```json
{
  "chunk_id": "your_crop_stage_disease_001",
  "source_document": "your_guide.json",
  "crop": "your_crop",
  "crop_botanical_family": "family_name",
  "growth_stage": "vegetative",
  "pest_or_disease": "Disease Name",
  "disease_aliases": ["alias1", "local_name"],
  "symptom_keywords": ["symptom1", "symptom2"],
  "product_name": "Product Name",
  "active_ingredient": "ingredient",
  "dose_per_acre": "200ml",
  "water_volume": "200L",
  "timing": "Early morning",
  "spray_day": 30,
  "safety_interval_days": 21,
  "application_method": "Foliar spray",
  "yield_loss_if_untreated": "25-35%",
  "language": "en"
}
```

Then ingest:

```bash
python scripts/ingest_kb.py --file your_data.json --language en
```

---

## 🧪 Running Tests

```bash
cd backend
pip install -r requirements.txt
pytest tests/ -v
```

---

## 🌍 Multilingual Support

| Language | Script     | Auto-detected from |
| -------- | ---------- | ------------------ |
| Hindi    | Devanagari | हिंदी markers      |
| Marathi  | Devanagari | मराठी markers      |
| English  | Latin      | Default fallback   |

Advisory output, immediate actions, and KVK referrals are all in the farmer's detected language.

---

## 📡 API Reference

### `POST /api/v1/diagnose`

```json
{
  "request_id": "uuid",
  "images": ["base64..."],
  "crop": "cotton",
  "growth_stage": "vegetative",
  "language": "hindi",
  "location": "Yavatmal, Maharashtra",
  "query": "माझ्या कापसाला किड लागली आहे"
}
```

Response statuses:

- `success` — full advisory returned
- `low_confidence` — image too unclear, action_required contains guidance
- `no_kb_match` — crop/disease not in KB
- `error` — pipeline error

### `POST /api/v1/admin/ingest/file`

```json
{ "document_path": "./data/my_guide.json", "language": "en" }
```

### `GET /api/v1/health`

Returns service status, model names, KB readiness.

---

## 🔒 Safety Guarantees

1. No product name is ever invented — all come from the knowledge base
2. `safety_waiting_period` is never omitted for any product
3. Max 3 products per response to avoid farmer confusion
4. CRITICAL severity always includes KVK referral
5. Confidence < 0.60 blocks treatment recommendations entirely
6. No pesticide recommended within 30 days of harvest unless KB explicitly permits
