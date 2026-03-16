/**
 * TerraWatch Analysis Worker
 * Picks jobs from BullMQ, runs the full pipeline:
 *   1. Fetch GEE imagery for the region
 *   2. Call FastAPI /detect (change detection)
 *   3. Call FastAPI /predict (future prediction)
 *   4. Save results to MongoDB
 *   5. Emit WebSocket progress events
 *
 * Run with: node src/workers/analysisWorker.js
 */

require('dotenv').config({ path: '../.env' })
const { Worker }  = require('bullmq')
const axios       = require('axios')
const mongoose    = require('mongoose')
const fs          = require('fs')
const path        = require('path')
const { createServer } = require('http')
const { Server }  = require('socket.io')
const Job         = require('../models/Job')

const AI_URL      = process.env.AI_SERVICE_URL || 'http://localhost:8001'
const MONGO_URI   = process.env.MONGO_URI      || 'mongodb://localhost:27017/terrawatch'
const RESULTS_DIR = 'D:\\Projects\\TerraWatch\\backend\\results'

fs.mkdirSync(RESULTS_DIR, { recursive: true })

// ── MongoDB ──────────────────────────────────────────────────────────────
mongoose.connect(MONGO_URI).then(() => console.log('✅ Worker connected to MongoDB'))

// ── Socket.io (for progress events) ─────────────────────────────────────
// Worker connects to the main server's socket via HTTP emit endpoint
async function emitProgress(io, jobId, data) {
  try {
    await axios.post(`http://localhost:${process.env.PORT || 3001}/internal/progress`, {
      jobId, ...data
    })
  } catch (_) {
    // Non-critical — frontend will poll /api/jobs/:jobId as fallback
  }
}


// ── GEE Fetch (Python subprocess) ────────────────────────────────────────
const { execFile } = require('child_process')
const util         = require('util')
const execFileAsync = util.promisify(execFile)

async function fetchGEEArrays(region, yearA, yearB) {
  /**
   * Calls a Python script that fetches GEE arrays for the given region.
   * Returns paths to saved .npy files.
   */
const scriptPath = 'D:\\Projects\\TerraWatch\\backend\\ai_service\\gee_fetch.py'
  const regionJson = JSON.stringify(region)

const { stdout } = await execFileAsync('D:\\miniconda3\\envs\\terrawatch\\python.exe', [
    scriptPath,
    '--region', regionJson,
    '--years',  `${yearA},${yearB}`,
    '--output', RESULTS_DIR,
  ], { timeout: 300_000 })   // 5 min timeout

  return JSON.parse(stdout.trim())   // { yearA: '/path/a.npy', yearB: '/path/b.npy' }
}


// ── Read + encode numpy array ─────────────────────────────────────────────
function readAndEncode(filePath) {
  const buf = fs.readFileSync(filePath)
  return buf.toString('base64')
}


// ── Main Worker ───────────────────────────────────────────────────────────
const worker = new Worker('analysis', async (bullJob) => {
  const { jobId, region, yearA, yearB } = bullJob.data
  console.log(`\n🔧 Processing job ${jobId}  (${yearA}→${yearB})`)

  const update = async (status, progress, message) => {
    await Job.findOneAndUpdate({ jobId }, { status, progress, message })
    await emitProgress(null, jobId, { status, progress, message })
    console.log(`   [${jobId}] ${progress}% — ${message}`)
  }

  try {
    // ── Step 1: Fetch GEE imagery ────────────────────────────────────
    await update('fetching', 10, 'Fetching satellite imagery from Google Earth Engine...')

    let arrayPaths
    try {
      arrayPaths = await fetchGEEArrays(region, yearA, yearB)
    } catch (err) {
      throw new Error(`GEE fetch failed: ${err.message}`)
    }

    await update('fetching', 35, `Imagery fetched for ${yearA} and ${yearB}`)

    // ── Step 2: Change Detection ─────────────────────────────────────
    await update('detecting', 40, 'Running change detection model...')

    const detectRes = await axios.post(`${AI_URL}/detect`, {
      array_a: readAndEncode(arrayPaths[yearA]),
      array_b: readAndEncode(arrayPaths[yearB]),
      year_a:  yearA,
      year_b:  yearB,
    }, { timeout: 120_000 })

    const { change_mask, change_prob, changed_pct, change_heatmap } = detectRes.data
    await update('detecting', 60, `Change detection complete — ${changed_pct.toFixed(1)}% area changed`)

    // Save change arrays to disk
    const maskPath = path.join(RESULTS_DIR, `${jobId}_change_mask.b64`)
    const probPath = path.join(RESULTS_DIR, `${jobId}_change_prob.b64`)
    fs.writeFileSync(maskPath, change_mask)
    fs.writeFileSync(probPath, change_prob)

    // Save heatmap PNG to disk for static serving
    const heatmapFilename = `${jobId}_heatmap.png`
    const heatmapPath = path.join(RESULTS_DIR, heatmapFilename)
    if (change_heatmap) {
      fs.writeFileSync(heatmapPath, Buffer.from(change_heatmap, 'base64'))
    }

    // ── Step 3: Future Prediction ────────────────────────────────────
    await update('predicting', 65, 'Running future prediction model...')

    // For prediction we need the NDVI frames — use what GEE returned
    // Here we pass arrayA and arrayB as the sequence (simplified)
const predictRes = await axios.post(`${AI_URL}/predict`, {
  frames: [
    readAndEncode(arrayPaths[yearA]),
    readAndEncode(arrayPaths[yearB]),
    readAndEncode(arrayPaths[yearB]),  // duplicate last frame to satisfy min 3 requirement
  ],
  years: [yearA, yearB, yearB],
}, { timeout: 120_000 })

    const { predicted_frame, mean_ndvi, trend, predicted_year } = predictRes.data
    await update('predicting', 85, `Prediction complete — NDVI trend: ${trend}`)

    // Save prediction
    const predPath = path.join(RESULTS_DIR, `${jobId}_predicted.b64`)
    fs.writeFileSync(predPath, predicted_frame)

    // ── Step 4: Save final results ───────────────────────────────────
    const changeHeatmapUrl = `/results/${heatmapFilename}`
    await Job.findOneAndUpdate({ jobId }, {
      status:      'complete',
      progress:    100,
      message:     'Analysis complete',
      completedAt: new Date(),
      results: {
        changedPct:       changed_pct,
        trend,
        meanNdvi:         mean_ndvi,
        predictedYear:    predicted_year,
        changeMaskPath:   maskPath,
        changeProbPath:   probPath,
        predictedPath:    predPath,
        changeHeatmapUrl,
      }
    })

    await emitProgress(null, jobId, {
      status: 'complete', progress: 100,
      message: 'Analysis complete',
      results: { changedPct: changed_pct, trend, meanNdvi: mean_ndvi, predictedYear: predicted_year, changeHeatmapUrl }
    })

    console.log(`✅ Job ${jobId} complete — ${changed_pct.toFixed(1)}% changed, trend: ${trend}`)

  } catch (err) {
    console.error(`❌ Job ${jobId} failed:`, err.message)
    await Job.findOneAndUpdate({ jobId }, {
      status:  'failed',
      progress: 0,
      error:   err.message,
      message: `Failed: ${err.message}`,
    })
    await emitProgress(null, jobId, { status: 'failed', error: err.message })
    throw err   // Let BullMQ handle retry
  }

}, {
  connection: {
    host: process.env.REDIS_HOST || 'localhost',
    port: process.env.REDIS_PORT || 6379,
  },
  concurrency: 1,   // One job at a time (GPU constraint)
})

worker.on('completed', job => console.log(`✅ BullMQ job ${job.id} completed`))
worker.on('failed',    (job, err) => console.error(`❌ BullMQ job ${job.id} failed:`, err.message))

console.log('🔧 TerraWatch Analysis Worker running...')
console.log(`   AI Service: ${AI_URL}`)
console.log(`   MongoDB:    ${MONGO_URI}`)
console.log(`   Results:    ${RESULTS_DIR}`)