/**
 * TerraWatch Analysis Worker
 * Picks jobs from BullMQ and runs the full pipeline:
 *   1. Fetch GEE imagery  (Python subprocess — category-aware bands)
 *   2. POST /detect       (U-Net with category-specific band triplet)
 *   3. POST /predict      (ConvLSTM on the correct spectral index)
 *   4. Save results to MongoDB
 *   5. Emit WebSocket progress events via /internal/progress
 *
 * Run with: node src/workers/analysisWorker.js
 */

require('dotenv').config({ path: '../.env' })
const { Worker }  = require('bullmq')
const axios       = require('axios')
const mongoose    = require('mongoose')
const fs          = require('fs')
const path        = require('path')
const { execFile } = require('child_process')
const util        = require('util')
const Job         = require('../models/Job')

const execFileAsync = util.promisify(execFile)

const AI_URL      = process.env.AI_SERVICE_URL || 'http://localhost:8001'
const MONGO_URI   = process.env.MONGO_URI      || 'mongodb://localhost:27017/terrawatch'
const RESULTS_DIR = process.env.RESULTS_DIR    || 'D:\\Projects\\TerraWatch\\backend\\results'
const PYTHON_BIN  = process.env.PYTHON_BIN     || 'D:\\miniconda3\\envs\\terrawatch\\python.exe'
const GEE_SCRIPT  = process.env.GEE_SCRIPT     || 'D:\\Projects\\TerraWatch\\backend\\ai_service\\gee_fetch.py'
const GEE_PROJECT = process.env.GEE_PROJECT    || 'terrawatch-489906'

fs.mkdirSync(RESULTS_DIR, { recursive: true })

// ── MongoDB ───────────────────────────────────────────────────────────────
mongoose.connect(MONGO_URI).then(() => console.log('✅ Worker connected to MongoDB'))

// ── Emit progress to main server (→ WebSocket clients) ───────────────────
async function emitProgress(jobId, data) {
  try {
    await axios.post(`http://localhost:${process.env.PORT || 3001}/internal/progress`, {
      jobId, ...data
    })
  } catch (_) {
    // Non-critical — frontend polls /api/jobs/:jobId as fallback
  }
}

// ── GEE fetch (Python subprocess) ────────────────────────────────────────
async function fetchGEEArrays(region, yearA, yearB, analysisType) {
  const regionJson = JSON.stringify(region)
  const { stdout } = await execFileAsync(PYTHON_BIN, [
    GEE_SCRIPT,
    '--region',        regionJson,
    '--years',         `${yearA},${yearB}`,
    '--output',        RESULTS_DIR,
    '--project',       GEE_PROJECT,
    '--analysis_type', analysisType,   // ← tells gee_fetch.py which bands to pull
  ], { timeout: 300_000 })

  return JSON.parse(stdout.trim())  // { "2016": "/path/2016_vegetation.npy", ... }
}

// ── Read file and base64-encode ───────────────────────────────────────────
function readAndEncode(filePath) {
  return fs.readFileSync(filePath).toString('base64')
}

// ── Main worker ───────────────────────────────────────────────────────────
const worker = new Worker('analysis', async (bullJob) => {
  const { jobId, region, yearA, yearB, analysisType = 'vegetation' } = bullJob.data
  console.log(`\n🔧 Processing job ${jobId}  (${yearA}→${yearB})  type=${analysisType}`)

  const update = async (status, progress, message) => {
    await Job.findOneAndUpdate({ jobId }, { status, progress, message })
    await emitProgress(jobId, { status, progress, message })
    console.log(`   [${jobId}] ${progress}% — ${message}`)
  }

  try {
    // ── Step 1: Fetch GEE imagery ───────────────────────────────────────
    await update('fetching', 10, `Fetching ${analysisType} satellite imagery from Google Earth Engine...`)

    let arrayPaths
    try {
      arrayPaths = await fetchGEEArrays(region, yearA, yearB, analysisType)
    } catch (err) {
      throw new Error(`GEE fetch failed: ${err.message}`)
    }

    await update('fetching', 35, `Imagery fetched for ${yearA} and ${yearB}`)

    // ── Step 2: Change Detection ────────────────────────────────────────
    await update('detecting', 40, `Running ${analysisType} change detection model...`)

    const detectRes = await axios.post(`${AI_URL}/detect`, {
      array_a:       readAndEncode(arrayPaths[yearA]),
      array_b:       readAndEncode(arrayPaths[yearB]),
      year_a:        yearA,
      year_b:        yearB,
      analysis_type: analysisType,    // ← U-Net picks the right band triplet
    }, { timeout: 120_000 })

    const {
      change_mask, change_prob, changed_pct,
      change_heatmap, primary_index, index_label,
    } = detectRes.data

    await update('detecting', 60,
      `Change detection complete — ${changed_pct.toFixed(1)}% changed, ${index_label}=${primary_index.toFixed(3)}`)

    // Persist change arrays to disk
    const maskPath = path.join(RESULTS_DIR, `${jobId}_change_mask.b64`)
    const probPath = path.join(RESULTS_DIR, `${jobId}_change_prob.b64`)
    fs.writeFileSync(maskPath, change_mask)
    fs.writeFileSync(probPath, change_prob)

    // Persist heatmap PNG
    const heatmapFilename = `${jobId}_heatmap.png`
    const heatmapPath     = path.join(RESULTS_DIR, heatmapFilename)
    if (change_heatmap) {
      fs.writeFileSync(heatmapPath, Buffer.from(change_heatmap, 'base64'))
    }

    // ── Step 3: Future Prediction ───────────────────────────────────────
    await update('predicting', 65, `Running ${analysisType} future prediction model...`)

    const predictRes = await axios.post(`${AI_URL}/predict`, {
      frames: [
        readAndEncode(arrayPaths[yearA]),
        readAndEncode(arrayPaths[yearB]),
        readAndEncode(arrayPaths[yearB]),  // duplicate last frame to satisfy min-3 requirement
      ],
      years:         [yearA, yearB, yearB],
      analysis_type: analysisType,         // ← ConvLSTM uses the right spectral index
    }, { timeout: 120_000 })

    const { predicted_frame, mean_index, trend, predicted_year, index_label: predLabel } = predictRes.data

    await update('predicting', 85, `Prediction complete — ${predLabel} trend: ${trend}`)

    // Persist prediction
    const predPath = path.join(RESULTS_DIR, `${jobId}_predicted.b64`)
    fs.writeFileSync(predPath, predicted_frame)

    // ── Step 4: Save final results ──────────────────────────────────────
    const changeHeatmapUrl = `/results/${heatmapFilename}`

    await Job.findOneAndUpdate({ jobId }, {
      status:      'complete',
      progress:    100,
      message:     'Analysis complete',
      completedAt: new Date(),
      results: {
        changedPct:       changed_pct,
        trend,
        meanNdvi:         mean_index,     // kept for backwards compat
        primaryIndex:     mean_index,
        indexLabel:       predLabel,
        analysisType,                     // echoed so frontend knows the category
        predictedYear:    predicted_year,
        changeMaskPath:   maskPath,
        changeProbPath:   probPath,
        predictedPath:    predPath,
        changeHeatmapUrl,
      },
    })

    await emitProgress(jobId, {
      status:   'complete',
      progress: 100,
      message:  'Analysis complete',
      results: {
        changedPct:       changed_pct,
        trend,
        meanNdvi:         mean_index,
        primaryIndex:     mean_index,
        indexLabel:       predLabel,
        analysisType,
        predictedYear:    predicted_year,
        changeHeatmapUrl,
      },
    })

    console.log(`✅ Job ${jobId} complete — ${changed_pct.toFixed(1)}% changed, trend: ${trend}`)

  } catch (err) {
    console.error(`❌ Job ${jobId} failed:`, err.message)
    await Job.findOneAndUpdate({ jobId }, {
      status:   'failed',
      progress: 0,
      error:    err.message,
      message:  `Failed: ${err.message}`,
    })
    await emitProgress(jobId, { status: 'failed', error: err.message })
    throw err  // let BullMQ handle retry
  }

}, {
  connection: {
    host: process.env.REDIS_HOST || 'localhost',
    port: process.env.REDIS_PORT || 6379,
  },
  concurrency: 1,  // one job at a time (GPU constraint)
})

worker.on('completed', job => console.log(`✅ BullMQ job ${job.id} completed`))
worker.on('failed',    (job, err) => console.error(`❌ BullMQ job ${job.id} failed:`, err.message))

console.log('🔧 TerraWatch Analysis Worker running...')
console.log(`   AI Service: ${AI_URL}`)
console.log(`   MongoDB:    ${MONGO_URI}`)
console.log(`   Results:    ${RESULTS_DIR}`)