# 🌍 TerraWatch — AI-Powered Satellite Environmental Monitoring & Predictive Intelligence

TerraWatch is a full-stack, distributed Earth Observation (EO) and geospatial artificial intelligence platform. It analyzes multi-temporal, multi-spectral satellite imagery (Sentinel-2, Landsat) to detect environmental changes—such as **deforestation, urban expansion, water body depletion, and vegetation loss**—using Deep Siamese Convolutional Networks (U-Net) and forecasts future ecological shifts using Convolutional LSTM (ConvLSTM) networks.

---

## 🏗️ System Architecture

```
                                  ┌────────────────────────┐
                                  │   Next.js 16 Frontend   │
                                  │  (Leaflet + Socket.io) │
                                  └───────────┬────────────┘
                                              │ HTTP / WebSocket
                                              ▼
                                  ┌────────────────────────┐
                                  │  Node.js API Service   │
                                  │   (Express + BullMQ)   │
                                  └─────┬────────────┬─────┘
                                        │            │
                         Job Dispatch   │            │  Job State & Storage
                                        ▼            ▼
                   ┌────────────────────────┐   ┌───────────────────────┐
                   │     Redis (BullMQ)     │   │        MongoDB        │
                   │      (Port: 6379)      │   │     (Port: 27017)     │
                   └────────────┬───────────┘   └───────────────────────┘
                                │
                                ▼
                   ┌────────────────────────┐
                   │  Node.js Queue Worker  │
                   └────────────┬───────────┘
                                │
           ┌────────────────────┴────────────────────┐
           │ Calls Python Process                    │ HTTP API (/detect, /predict)
           ▼                                         ▼
┌────────────────────────┐              ┌────────────────────────┐
│  Google Earth Engine   │              │   FastAPI AI Service   │
│   (GEE Multi-Band)     │              │  (Siamese U-Net +      │
│  B2,B3,B4,B8,NDVI,etc. │              │   ConvLSTM Forecaster) │
└────────────────────────┘              └────────────────────────┘
```

---

## ✨ Key Features

- **Interactive Geospatial Dashboard:** Draw custom polygons over any region on Earth and compare historical time intervals (2015–2024+).
- **Multi-Spectral Satellite Ingestion:** Integrates with Google Earth Engine (GEE) to extract 8-band imagery including Blue, Green, Red, Near-Infrared (NIR), Short-Wave Infrared (SWIR), NDVI, NDWI, and NDBI.
- **Deep Siamese Change Detection:** Uses Siamese ResNet-backed U-Net architectures to detect structural transitions between before/after image pairs.
- **Specialized Detection Profiles:**
  - 🪓 **Deforestation & Canopy Loss:** NIR / Red false color with vegetation canopy thresholding.
  - 🏙️ **Urban & Infrastructure Expansion:** SWIR / NDBI false color for built-up surface tracking.
  - 💧 **Surface Water & Reservoir Depletion:** NDWI spectral tracking for droughts and flood mapping.
  - 🌿 **Vegetation Dynamics & Agriculture:** Multi-temporal NDVI monitoring.
- **Spatiotemporal Forecasting (ConvLSTM):** Predicts future satellite imagery indices (e.g., 2026–2028 forecast) based on historical time-series sequences.
- **AI-Powered Environmental Insights:** Integrated with LLMs (via Groq) to provide structured ecological reports and actionable summaries.

---

## 📁 Repository Structure

```
TerraWatch/
├── backend/
│   ├── ai_service/             # FastAPI AI microservice & inference pipeline
│   │   ├── main.py             # FastAPI app with /detect and /predict endpoints
│   │   ├── gee_fetch.py        # Earth Engine multi-spectral data fetcher
│   │   ├── train_india.py      # Multi-spectral India change detection trainer
│   │   ├── india_sampler.py    # GEE dataset sampler for Asia-Pacific regions
│   │   ├── clean_dataset.py    # Dataset quality filtering & validation
│   │   ├── test_inference.py   # AI inference testing script
│   │   ├── requirements.txt    # Python dependencies for AI Service
│   │   └── legacy/             # Model training scripts (WHU-CD, S2Looking)
│   ├── node_service/           # Express.js REST API & Queue Worker
│   │   ├── src/
│   │   │   ├── server.js       # Express server & Socket.io server
│   │   │   ├── routes/jobs.js  # Job creation and status retrieval endpoints
│   │   │   ├── workers/        # BullMQ background job processor
│   │   │   └── models/Job.js   # Mongoose Job schema
│   │   ├── package.json        # Node.js backend dependencies
│   │   └── .env.example        # Backend environment template
│   └── results/                # Temporary directory for inference masks & heatmaps
├── frontend/                   # Next.js 16 Web Application
│   ├── app/                    # Next.js App Router & API routes
│   ├── components/             # React components (MapPanel, AnalysisPanel, etc.)
│   ├── lib/                    # TypeScript interfaces and Socket client
│   ├── package.json            # Frontend dependencies
│   └── .env.example            # Frontend environment template
├── models/                     # Checkpoints & training metadata (weights gitignored)
├── notebooks/                  # Interactive research & prototyping notebooks
│   ├── phase1_data_pipeline.ipynb
│   ├── phase2_change_detection.ipynb
│   └── phase3_prediction.ipynb
├── data/                       # Local dataset directory (gitignored due to size)
├── .gitignore                  # Git exclusions for datasets, weights, and secrets
└── README.md                   # Project documentation
```

---

## 🚀 Quick Start & Running the Project

Running the full TerraWatch system requires **5 processes** (services can be run concurrently in separate terminals).

### Prerequisites

- **Node.js** (v18.x or v20.x+)
- **Python** (3.10+) & **Conda**
- **Docker** (for Redis & MongoDB) or locally running instances
- **NVIDIA GPU** (Optional, recommended for PyTorch CUDA acceleration)
- **Google Earth Engine (GEE)** enabled Google Account / GCP Project

---

### Terminal 1: Redis & MongoDB (Docker)

Start Redis (for BullMQ queue) and MongoDB (for persistent job storage):

```bash
# Start Redis
docker run -d --name redis -p 6379:6379 redis:alpine

# Start MongoDB (if not running locally)
docker run -d --name mongodb -p 27017:27017 mongo:latest
```

---

### Terminal 2: AI Microservice (FastAPI + PyTorch)

1. Create and activate the Conda environment:
   ```bash
   conda create -n terrawatch python=3.10 -y
   conda activate terrawatch
   ```

2. Install dependencies:
   ```bash
   cd backend/ai_service
   pip install -r requirements.txt
   ```

3. Authenticate Google Earth Engine (First time only):
   ```bash
   earthengine authenticate
   ```

4. Launch the AI inference service:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8001 --reload
   ```
   *Health check:* `http://localhost:8001/health`  
   *Swagger Docs:* `http://localhost:8001/docs`

---

### Terminal 3: Node.js API Service

1. Navigate to the Node service directory and install packages:
   ```bash
   cd backend/node_service
   cp .env.example .env
   npm install
   ```

2. Start the API server:
   ```bash
   npm run dev
   ```
   *API Running at:* `http://localhost:3001`

---

### Terminal 4: Background Queue Worker

In a separate terminal, start the BullMQ worker that coordinates GEE data fetching and dispatches inference jobs:

```bash
cd backend/node_service
npm run worker
```

---

### Terminal 5: Next.js Frontend Dashboard

1. Navigate to the frontend directory:
   ```bash
   cd frontend
   cp .env.example .env.local
   npm install
   ```

2. Start the development server:
   ```bash
   npm run dev
   ```
   *Open in browser:* `http://localhost:3000`

---

## 📊 Dataset Installation & Training Guide

> [!NOTE]
> Training datasets are large (multi-gigabyte imagery) and are excluded from Git via `.gitignore`. Follow the instructions below to acquire, structure, and train models using open-source remote sensing datasets or custom GEE samples.

```
data/
├── levir_cd/          # Urban change detection dataset
├── whu_cd/            # Wuhan building change detection dataset
├── s2looking/         # Satellite rural & forest change detection dataset
├── india/             # Custom multi-spectral sampled dataset (GEE)
└── arrays/            # Historical numpy arrays for prototyping
```

---

### 1. Google Earth Engine (Dynamic & Custom Sampling)

TerraWatch includes scripts to directly download cloud-free multi-spectral composites from Sentinel-2 / Landsat anywhere in the world.

- **Sample regions across India/Asia-Pacific:**
  ```bash
  cd backend/ai_service
  python india_sampler.py
  ```
- **Validate & clean dataset pairs:**
  ```bash
  python clean_dataset.py
  python dedup_check.py
  ```
- **Train custom multi-spectral model:**
  ```bash
  python train_india.py
  ```

---

### 2. LEVIR-CD Dataset (Urban Building Changes)

- **Description:** 637 bi-temporal image pairs (0.5m/pixel) focusing on urban and building development in Texas, USA.
- **Download:** Available on [Kaggle LEVIR-CD](https://www.kaggle.com/datasets/mdrifaturrahman33/levir-cd-change-detection).
- **Directory Placement:**
  ```
  data/levir_cd/
  ├── train/
  │   ├── A/       # Time 1 images (.png)
  │   ├── B/       # Time 2 images (.png)
  │   └── label/   # Binary change masks (.png)
  └── test/
      ├── A/
      ├── B/
      └── label/
  ```
- **Training:** Open and run `notebooks/phase2_change_detection.ipynb`.

---

### 3. WHU Building Change Detection (WHU-CD)

- **Description:** High-resolution aerial and satellite imagery of building reconstruction in Wuhan, China.
- **Download:** Available via [Wuhan University GPCV](http://gpcv.whu.edu.cn/data/building_dataset.html) or [Kaggle WHU-CD](https://www.kaggle.com/datasets/whucd-dataset-unmodified-from-website).
- **Directory Placement:**
  ```
  data/whu_cd/
  └── Building change detection dataset_add/
      └── 1. The two-period image data/
          ├── 2012/splited_images/
          ├── 2016/splited_images/
          └── change_label/
  ```
- **Preprocessing & Training:**
  ```bash
  cd backend/ai_service
  python legacy/prep_whu_labels.py
  python legacy/train_urban.py
  ```

---

### 4. S2Looking Dataset (Forest & Rural Changes)

- **Description:** Global Sentinel-2 side-looking change detection dataset with rural and forestry coverage.
- **Download:** Available on GitHub [S2Looking/Dataset](https://github.com/S2Looking/Dataset) and Kaggle.
- **Directory Placement:**
  ```
  data/s2looking/
  ├── train/
  │   ├── Image1/
  │   ├── Image2/
  │   └── label/
  ├── val/
  └── test/
  ```
- **Training:**
  ```bash
  cd backend/ai_service
  python legacy/train_deforestation.py
  ```

---

## ⚙️ Environment Variables Reference

### Backend (`backend/node_service/.env`)
| Variable | Default | Description |
|---|---|---|
| `PORT` | `3001` | Port for Express API and WebSocket server |
| `MONGO_URI` | `mongodb://localhost:27017/terrawatch` | MongoDB connection connection string |
| `REDIS_HOST` | `localhost` | Redis server hostname |
| `REDIS_PORT` | `6379` | Redis server port |
| `AI_SERVICE_URL` | `http://localhost:8001` | URL of the Python FastAPI service |
| `GEE_PROJECT_ID` | `your-gcp-project-id` | Google Cloud / Earth Engine Project ID |
| `RESULTS_DIR` | `./backend/results` | Storage path for rendered masks & heatmaps |

### Frontend (`frontend/.env.local`)
| Variable | Default | Description |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:3001` | Backend Node.js REST API URL |
| `NEXT_PUBLIC_AI_SERVICE_URL` | `http://localhost:8001` | AI Service URL |
| `GROQ_API_KEY` | `gsk_...` | Groq API Key for LLM summary generation |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | LLM model for environmental analysis |

---

## 📄 License

This project is licensed under the MIT License — see the repository for details.
