require('dotenv').config()
const express    = require('express')
const http       = require('http')
const cors       = require('cors')
const mongoose   = require('mongoose')
const { Server } = require('socket.io')
const path       = require('path')
const jobsRouter = require('./routes/jobs')

const app    = express()
const server = http.createServer(app)
const io     = new Server(server, {
  cors: { origin: '*', methods: ['GET', 'POST'] }
})

const PORT      = process.env.PORT      || 3001
const MONGO_URI = process.env.MONGO_URI || 'mongodb://localhost:27017/terrawatch'

// RESULTS_DIR must match exactly what the worker uses.
// Set RESULTS_DIR in .env — both server and worker read it from there.
// Fallback: D:\Projects\TerraWatch\backend\results (worker default)
const RESULTS_DIR = process.env.RESULTS_DIR
  || path.join('D:', 'Projects', 'TerraWatch', 'backend', 'results')

console.log(`📁 Serving static results from: ${RESULTS_DIR}`)

// ── Middleware ────────────────────────────────────────────────────────────
app.use(cors())
app.use(express.json({ limit: '50mb' }))

// Static file serving for heatmap PNGs — MUST match RESULTS_DIR in worker
app.use('/results', express.static(RESULTS_DIR))

// ── MongoDB ───────────────────────────────────────────────────────────────
mongoose.connect(MONGO_URI)
  .then(() => console.log('✅ Connected to MongoDB'))
  .catch(err => console.error('❌ MongoDB connection error:', err))

// ── Socket.io ─────────────────────────────────────────────────────────────
io.on('connection', socket => {
  console.log(`🔌 Client connected: ${socket.id}`)

  socket.on('subscribe', jobId => {
    socket.join(`job:${jobId}`)
    console.log(`   ${socket.id} subscribed to job:${jobId}`)
  })

  socket.on('disconnect', () => {
    console.log(`🔌 Client disconnected: ${socket.id}`)
  })
})

// Internal endpoint — worker posts progress here → emitted to subscribed clients
app.post('/internal/progress', (req, res) => {
  const { jobId, ...data } = req.body
  io.to(`job:${jobId}`).emit('progress', { jobId, ...data })
  res.sendStatus(200)
})

// ── Routes ────────────────────────────────────────────────────────────────
app.use('/api/jobs', jobsRouter)

app.get('/health', (req, res) => {
  res.json({
    status:     'ok',
    service:    'terrawatch-node',
    resultsDir: RESULTS_DIR,
    mongo:      mongoose.connection.readyState === 1 ? 'connected' : 'disconnected',
  })
})

app.use((req, res) => {
  res.status(404).json({ error: `Route not found: ${req.method} ${req.path}` })
})

app.use((err, req, res, next) => {
  console.error(err)
  res.status(500).json({ error: err.message })
})

// ── Start ─────────────────────────────────────────────────────────────────
server.listen(PORT, () => {
  console.log(`\n🚀 TerraWatch Node backend running`)
  console.log(`   API:      http://localhost:${PORT}`)
  console.log(`   Health:   http://localhost:${PORT}/health`)
  console.log(`   Results:  http://localhost:${PORT}/results/<filename>`)
  console.log(`\n   Start worker: npm run worker`)
})

module.exports = { app, io }