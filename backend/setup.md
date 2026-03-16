# TerraWatch — Phase 4 Backend Setup

## Architecture

```
Frontend (Phase 5)
    │
    ▼
Node.js :3001          ← Express + Socket.io
    │   └── BullMQ → Redis
    │           │
    │       Worker process
    │           │
    │     ┌─────┴──────┐
    │     │             │
    │   GEE fetch    FastAPI :8001
    │   (Python)     /detect
    │                /predict
    │
    └── MongoDB (job storage)
```

---

## Step 1 — Install Redis

Redis is required for BullMQ job queue.

**Windows (via Docker):**
```bash
docker run -d --name redis -p 6379:6379 redis:alpine
```

**Or install Redis on Windows directly:**
Download from: https://github.com/microsoftarchive/redis/releases

Verify Redis is running:
```bash
docker exec -it redis redis-cli ping
# Should return: PONG
```

---

## Step 2 — Start FastAPI (AI Service)

Open a terminal in your `terrawatch` conda environment:

```bash
cd TerraWatch/terrawatch-backend/ai_service
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

Verify it's working:
```
http://localhost:8001/health
http://localhost:8001/docs   ← Swagger UI
```

Expected response:
```json
{
  "status": "ok",
  "device": "cuda",
  "unet": true,
  "convlstm": true
}
```

---

## Step 3 — Start Node.js Backend

Open a NEW terminal (regular, not conda):

```bash
cd TerraWatch/terrawatch-backend/node_service
cp .env.example .env       # copy env file
npm install
npm run dev                # starts server with nodemon
```

Verify:
```
http://localhost:3001/health
```

---

## Step 4 — Start the Worker

Open a THIRD terminal:

```bash
cd TerraWatch/terrawatch-backend/node_service
npm run worker
```

---

## Step 5 — Test the full pipeline

Submit a test job:
```bash
curl -X POST http://localhost:3001/api/jobs \
  -H "Content-Type: application/json" \
  -d '{
    "region": {
      "type": "Polygon",
      "coordinates": [[
        [-62.50, -4.00],
        [-62.00, -4.00],
        [-62.00, -3.50],
        [-62.50, -3.50],
        [-62.50, -4.00]
      ]]
    },
    "yearA": 2016,
    "yearB": 2024
  }'
```

Check job status:
```bash
curl http://localhost:3001/api/jobs/{jobId}
```

---

## Running Services Summary

| Terminal | Command | Port |
|----------|---------|------|
| 1 | `docker run redis` | 6379 |
| 2 | `uvicorn main:app` (conda env) | 8001 |
| 3 | `npm run dev` | 3001 |
| 4 | `npm run worker` | — |

---

## File Structure

```
terrawatch-backend/
├── ai_service/
│   ├── main.py           ← FastAPI (models + inference)
│   ├── gee_fetch.py      ← GEE data fetcher (called by worker)
│   └── requirements.txt
└── node_service/
    ├── package.json
    ├── .env.example
    └── src/
        ├── server.js           ← Express + Socket.io
        ├── routes/
        │   └── jobs.js         ← POST /api/jobs, GET /api/jobs/:id
        ├── workers/
        │   └── analysisWorker.js  ← BullMQ worker
        └── models/
            └── Job.js          ← MongoDB schema
```