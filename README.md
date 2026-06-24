# SIGNIFY

SIGNIFY is a real-time ASL (American Sign Language) to text translator web app. Users sign into a webcam, the browser captures hand landmarks, the backend translates motion into raw text, and an optional AI polish layer turns signed sentence fragments into natural English.

## Stack

- Frontend: Next.js 14+, TypeScript, Tailwind CSS, Clerk auth, MediaPipe Hands, lucide-react, sonner
- Backend: FastAPI, WebSockets, PyTorch, MediaPipe, OpenCV, PostgreSQL
- AI polish: Groq default, user-provided Groq/Gemini/Anthropic keys, or local Ollama
- Deployment: Vercel for `frontend/`, Railway with Docker for `backend/`

## AI Provider Tiers

1. Default cloud polish: server-side Groq using the project API key.
2. User cloud keys: browser-side requests to Groq, Gemini, or Anthropic so user keys do not hit the SIGNIFY server.
3. Local polish: Ollama on `localhost:11434`, with model detection and local-only inference.

## Project Structure

```text
signify/
├── frontend/
│   └── app/
├── backend/
│   ├── routers/
│   ├── model/
│   └── data/
└── README.md
```

## Local Setup

Create environment files from the examples:

```bash
cp frontend/.env.example frontend/.env.local
cp backend/.env.example backend/.env
```

Install and run the frontend:

```bash
cd frontend
npm install
npm run dev
```

Create the backend virtual environment with Python 3.11:

```bash
cd backend
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

