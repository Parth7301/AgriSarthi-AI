#!/bin/bash
# AgriSarthi AI — Development Startup Script
set -e

echo "🌾 Starting AgriSarthi AI development environment..."

# ── Backend ──────────────────────────────────────────────────
echo ""
echo "📦 Setting up backend..."
cd backend

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "⚠️  Created .env from .env.example — please add your GROQ_API_KEY"
fi

pip install -r requirements.txt --quiet

echo "📚 Ingesting sample knowledge base..."
cd ..
python scripts/ingest_kb.py --dir backend/data/knowledge_base --language en

echo ""
echo "🚀 Starting backend on http://localhost:8000 ..."
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# ── Frontend ─────────────────────────────────────────────────
echo ""
echo "📦 Setting up frontend..."
cd ../frontend

if [ ! -f ".env.local" ]; then
  cp .env.example .env.local
fi

npm install --silent

echo ""
echo "🚀 Starting frontend on http://localhost:3000 ..."
npm run dev &
FRONTEND_PID=$!

echo ""
echo "✅ AgriSarthi AI is running:"
echo "   Backend  → http://localhost:8000"
echo "   Frontend → http://localhost:3000"
echo "   API Docs → http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop all services."

trap "kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; echo 'Stopped.'; exit 0" SIGINT SIGTERM
wait
