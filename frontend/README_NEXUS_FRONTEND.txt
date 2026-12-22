NEXUS frontend replacement
==========================

Included:
- React chat connected to the existing POST /chat endpoint
- API health indicator using GET /health
- Persistent conversation history in browser localStorage
- Search, reopen, and delete conversations
- Retrieval settings (top_k and min_relevance_score)
- Voice input using the browser Web Speech API
- Knowledge Base UI and upload client
- Analytics UI and metrics client
- Responsive workspace styling

Run:
1. Extract this frontend folder over your existing frontend folder (keep a backup first).
2. Open a terminal in frontend.
3. Run: npm install
4. Run: npm run dev
5. Keep the Python API running separately at http://127.0.0.1:8000.

Important backend boundary:
The current backend integration confirmed in the project is:
- GET /health
- POST /chat

The Knowledge Base screen expects:
- GET /documents -> JSON array or { "documents": [...] }
- POST /documents/upload -> multipart form field "files"

The Analytics screen expects:
- GET /analytics -> JSON object of summary metrics

Those three document/analytics endpoints were not present in the uploaded frontend archive or confirmed backend source. Until they are implemented in api.py, those screens will clearly report that the API is not connected. The frontend does not fabricate upload, ingestion, or analytics success.

API URL can be overridden by creating frontend/.env:
VITE_API_URL=http://127.0.0.1:8000

Conversation history is stored locally in this browser profile. It is not yet synchronized across devices or users.
