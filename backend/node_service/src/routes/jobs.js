const express  = require('express')
const { Queue } = require('bullmq')
const { v4: uuidv4 } = require('uuid')
const Job      = require('../models/Job')

const router = express.Router()

const VALID_ANALYSIS_TYPES = ['vegetation', 'deforestation', 'water', 'urban', 'landuse']

const analysisQueue = new Queue('analysis', {
  connection: {
    host: process.env.REDIS_HOST || 'localhost',
    port: process.env.REDIS_PORT || 6379,
  }
})


/**
 * POST /api/jobs
 * Submit a new analysis job.
 *
 * Body:
 * {
 *   region:       GeoJSON Polygon,
 *   yearA:        2016,
 *   yearB:        2024,
 *   analysisType: "deforestation"   ← new
 * }
 */
router.post('/', async (req, res) => {
  try {
    const { region, yearA, yearB, analysisType = 'vegetation' } = req.body

    if (!region || !yearA || !yearB) {
      return res.status(400).json({ error: 'region, yearA, yearB are required' })
    }
    if (yearA >= yearB) {
      return res.status(400).json({ error: 'yearA must be before yearB' })
    }
    if (!VALID_ANALYSIS_TYPES.includes(analysisType)) {
      return res.status(400).json({
        error: `analysisType must be one of: ${VALID_ANALYSIS_TYPES.join(', ')}`
      })
    }

    const jobId = uuidv4()

    // Save to MongoDB
    await Job.create({ jobId, region, yearA, yearB, analysisType })

    // Push to BullMQ — include analysisType so worker knows what to run
    await analysisQueue.add('analyse', { jobId, region, yearA, yearB, analysisType }, {
      jobId,
      attempts: 2,
      backoff: { type: 'exponential', delay: 5000 },
    })

    return res.status(201).json({
      jobId,
      status:       'queued',
      analysisType,
      message:      'Job queued successfully',
    })
  } catch (err) {
    console.error('POST /api/jobs error:', err)
    return res.status(500).json({ error: err.message })
  }
})


/**
 * GET /api/jobs/:jobId
 */
router.get('/:jobId', async (req, res) => {
  try {
    const job = await Job.findOne({ jobId: req.params.jobId })
    if (!job) return res.status(404).json({ error: 'Job not found' })

    return res.json({
      jobId:        job.jobId,
      status:       job.status,
      progress:     job.progress,
      message:      job.message,
      error:        job.error,
      yearA:        job.yearA,
      yearB:        job.yearB,
      analysisType: job.analysisType,
      results:      job.status === 'complete' ? job.results : null,
      createdAt:    job.createdAt,
      completedAt:  job.completedAt,
    })
  } catch (err) {
    return res.status(500).json({ error: err.message })
  }
})


/**
 * GET /api/jobs
 * List recent jobs (last 20).
 */
router.get('/', async (req, res) => {
  try {
    const jobs = await Job.find()
      .sort({ createdAt: -1 })
      .limit(20)
      .select('jobId status progress yearA yearB analysisType createdAt completedAt results.changedPct results.indexLabel')
    return res.json(jobs)
  } catch (err) {
    return res.status(500).json({ error: err.message })
  }
})


module.exports = router