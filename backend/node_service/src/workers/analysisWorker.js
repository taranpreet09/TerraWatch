/**
 * TerraWatch Analysis Worker
 * Picks jobs from BullMQ and runs the full pipeline:
 *   1. Fetch GEE imagery via python subprocess — now returns a grid of
 *      native-resolution 256×256 sub-tiles (any AOI size).
 *   2. POST /detect_tiled — U-Net runs per sub-tile with per-tile Otsu,
 *      results are stitched into a mosaic and the largest change cluster
 *      is reported as a hotspot with hectare area + geo-coords.
 *   3. POST /predict — ConvLSTM forecast on the center tile.
 *   4. Save results to MongoDB.
 *   5. Emit WebSocket progress events via /internal/progress.
 *
 * Run with: node src/workers/analysisWorker.js
 */

require('dotenv').config({ path: '../.env' })
const { Worker }   = require('bullmq')
const axios        = require('axios')
const mongoose     = require('mongoose')
const fs           = require('fs')
const path         = require('path')
const { execFile } = require('child_process')
const util         = require('util')
const Job          = require('../models/Job')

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

// ── GEE fetch (Python subprocess) — returns tiled grid ────────────────────
//
// GEE fetch time scales roughly linearly with tile count.  The old 10-min
// timeout was fine for the single-tile pipeline (~30 s per tile), but the
// tiled pipeline can legitimately need ~10-20 s per tile × dozens of tiles.
// We give it a generous 45-minute ceiling — enough for the MAX_GRID_TILES=100
// worst case at ~25 s/tile × 2 years, plus overhead.
const GEE_TIMEOUT_MS = 45 * 60 * 1000

async function fetchGEETiled(region, yearA, yearB, analysisType) {
  const regionJson = JSON.stringify(region)
  const { stdout } = await execFileAsync(PYTHON_BIN, [
    GEE_SCRIPT,
    '--region',        regionJson,
    '--years',         `${yearA},${yearB}`,
    '--output',        RESULTS_DIR,
    '--project',       GEE_PROJECT,
    '--analysis_type', analysisType,
  ], { timeout: GEE_TIMEOUT_MS, maxBuffer: 64 * 1024 * 1024 })

  // stdout JSON schema:
  // { grid:[R,C], bbox:[…], tile_km:2.56,
  //   years:{ "2018":[{row,col,path,bbox}, …], "2023":[…] } }
  const parsed = JSON.parse(stdout.trim())
  if (parsed.error) throw new Error(parsed.error)
  return parsed
}

// ── Read a file and base64-encode ────────────────────────────────────────
function readAndEncode(filePath) {
  return fs.readFileSync(filePath).toString('base64')
}

// ── Match tiles across the two years by (row, col) ────────────────────────
function pairTiles(tilesA, tilesB) {
  const idx = new Map()
  for (const t of tilesB) idx.set(`${t.row}:${t.col}`, t)
  const pairs = []
  for (const a of tilesA) {
    const b = idx.get(`${a.row}:${a.col}`)
    if (!b) continue
    pairs.push({
      row:    a.row,
      col:    a.col,
      path_a: a.path,
      path_b: b.path,
      bbox:   a.bbox,
    })
  }
  return pairs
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
    // ── Step 1: Fetch GEE imagery (tiled) ───────────────────────────────
    await update('fetching', 10, `Fetching ${analysisType} satellite imagery from GEE...`)

    let fetchResult
    try {
      fetchResult = await fetchGEETiled(region, yearA, yearB, analysisType)
    } catch (err) {
      throw new Error(`GEE fetch failed: ${err.message}`)
    }

    const [nRows, nCols] = fetchResult.grid
    const tilesA         = fetchResult.years[String(yearA)]
    const tilesB         = fetchResult.years[String(yearB)]
    if (!tilesA?.length || !tilesB?.length) {
      throw new Error('GEE returned no tiles for one of the requested years')
    }
    const pairs = pairTiles(tilesA, tilesB)
    if (!pairs.length) {
      throw new Error('Could not match tiles across the two years')
    }

    await update('fetching', 35,
      `Imagery fetched — ${nRows}×${nCols} grid (${pairs.length} tiles) at 10 m native`)

    // ── Step 2: Tiled Change Detection ──────────────────────────────────
    await update('detecting', 40,
      `Running ${analysisType} change detection on ${pairs.length} tile(s)...`)

    const detectRes = await axios.post(`${AI_URL}/detect_tiled`, {
      tiles:         pairs,
      grid:          fetchResult.grid,
      bbox:          fetchResult.bbox,
      year_a:        yearA,
      year_b:        yearB,
      analysis_type: analysisType,
    }, { timeout: 600_000, maxBodyLength: 128 * 1024 * 1024 })

    const {
      change_mask, change_prob, changed_pct, mean_prob,
      change_heatmap, primary_index, index_label,
      tile_grid, hotspot, hotspots,
    } = detectRes.data

    const hotspotMsg = hotspot
      ? `top hotspot ${hotspot.area_hectares} ha @ (${hotspot.center_lat.toFixed(3)}, ${hotspot.center_lon.toFixed(3)})`
      : 'no dense hotspot'

    await update('detecting', 60,
      `Detection complete — ${changed_pct.toFixed(1)}% AOI changed, ${hotspotMsg}`)

    // Persist arrays
    const maskPath = path.join(RESULTS_DIR, `${jobId}_change_mask.b64`)
    const probPath = path.join(RESULTS_DIR, `${jobId}_change_prob.b64`)
    fs.writeFileSync(maskPath, change_mask)
    fs.writeFileSync(probPath, change_prob)

    // Persist mosaic heatmap PNG (bounds = full AOI bbox on the frontend)
    const heatmapFilename = `${jobId}_heatmap.png`
    const heatmapPath     = path.join(RESULTS_DIR, heatmapFilename)
    if (change_heatmap) {
      fs.writeFileSync(heatmapPath, Buffer.from(change_heatmap, 'base64'))
    }

    // ── Step 3: Future Prediction (single tile is enough for a trend) ───
    await update('predicting', 65, `Running ${analysisType} future prediction model...`)

    // Pick the tile closest to the AOI centroid — best chance of representative canopy.
    const midRow = Math.floor(nRows / 2)
    const midCol = Math.floor(nCols / 2)
    const centerPair = pairs.find(p => p.row === midRow && p.col === midCol) || pairs[0]

    const predictRes = await axios.post(`${AI_URL}/predict`, {
      frames: [
        readAndEncode(centerPair.path_a),
        readAndEncode(centerPair.path_b),
        readAndEncode(centerPair.path_b),   // duplicate last to satisfy min-3
      ],
      years:         [yearA, yearB, yearB],
      analysis_type: analysisType,
    }, { timeout: 120_000 })

    const { predicted_frame, mean_index, trend, predicted_year,
            index_label: predLabel } = predictRes.data

    await update('predicting', 85, `Prediction complete — ${predLabel} trend: ${trend}`)

    const predPath = path.join(RESULTS_DIR, `${jobId}_predicted.b64`)
    fs.writeFileSync(predPath, predicted_frame)

    // ── Step 4: Save final results ──────────────────────────────────────
    const changeHeatmapUrl = `/results/${heatmapFilename}`

    const results = {
      changedPct:       changed_pct,
      trend,
      meanNdvi:         mean_index,
      primaryIndex:     mean_index,
      indexLabel:       predLabel,
      analysisType,
      predictedYear:    predicted_year,
      changeMaskPath:   maskPath,
      changeProbPath:   probPath,
      predictedPath:    predPath,
      changeHeatmapUrl,
      tileGrid:         tile_grid,
      aoiBbox:          fetchResult.bbox,
      hotspot:          hotspot || null,
      hotspots:         hotspots || [],
    }

    await Job.findOneAndUpdate({ jobId }, {
      status:      'complete',
      progress:    100,
      message:     'Analysis complete',
      completedAt: new Date(),
      results,
    })

    await emitProgress(jobId, {
      status:   'complete',
      progress: 100,
      message:  'Analysis complete',
      results,
    })

    console.log(`✅ Job ${jobId} complete — ${changed_pct.toFixed(1)}% AOI changed, ` +
                `${hotspots?.length || 0} hotspot(s), trend: ${trend}`)

  } catch (err) {
    console.error(`❌ Job ${jobId} failed:`, err.message)
    await Job.findOneAndUpdate({ jobId }, {
      status:   'failed',
      progress: 0,
      error:    err.message,
      message:  `Failed: ${err.message}`,
    })
    await emitProgress(jobId, { status: 'failed', error: err.message })
    throw err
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
