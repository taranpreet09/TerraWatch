/**
 * TerraWatch Node.js Backend
 *
 * Start with:
 *   node src/server.js          (production)
 *   npm run dev                 (development with nodemon)
 *
 * Then start the worker in a separate terminal:
 *   npm run worker
 */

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

const PORT        = process.env.PORT      || 3001
const MONGO_URI   = process.env.MONGO_URI || 'mongodb://localhost:27017/terrawatch'
const RESULTS_DIR = path.resolve(__dirname, '../../../results')

// ── Middleware ────────────────────────────────────────────────────────────
app.use(cors())
app.use(express.json({ limit: '50mb' }))   // arrays can be large

// Serve result images (heatmaps, etc.) as static files
app.use('/results', express.static(RESULTS_DIR))


// ── MongoDB ───────────────────────────────────────────────────────────────
mongoose.connect(MONGO_URI)
  .then(() => console.log('✅ Connected to MongoDB'))
  .catch(err => console.error('❌ MongoDB connection error:', err))


// ── Socket.io — progress events ───────────────────────────────────────────
const jobSockets = new Map()   // jobId → Set of socket ids

io.on('connection', socket => {
  console.log(`🔌 Client connected: ${socket.id}`)

  // Client subscribes to a specific job's progress
  socket.on('subscribe', jobId => {
    socket.join(`job:${jobId}`)
    console.log(`   ${socket.id} subscribed to job:${jobId}`)
  })

  socket.on('disconnect', () => {
    console.log(`🔌 Client disconnected: ${socket.id}`)
  })
})

// Internal endpoint — worker posts progress here → we emit to subscribed clients
app.post('/internal/progress', (req, res) => {
  const { jobId, ...data } = req.body
  io.to(`job:${jobId}`).emit('progress', { jobId, ...data })
  res.sendStatus(200)
})


// ── Routes ────────────────────────────────────────────────────────────────
app.use('/api/jobs', jobsRouter)

app.get('/health', (req, res) => {
  res.json({
    status:  'ok',
    service: 'terrawatch-node',
    mongo:   mongoose.connection.readyState === 1 ? 'connected' : 'disconnected',
  })
})

// 404 handler
app.use((req, res) => {
  res.status(404).json({ error: `Route not found: ${req.method} ${req.path}` })
})

// Error handler
app.use((err, req, res, next) => {
  console.error(err)
  res.status(500).json({ error: err.message })
})


// ── Start ─────────────────────────────────────────────────────────────────
server.listen(PORT, () => {
  console.log(`\n🚀 TerraWatch Node backend running`)
  console.log(`   API:       http://localhost:${PORT}`)
  console.log(`   Health:    http://localhost:${PORT}/health`)
  console.log(`   Jobs API:  http://localhost:${PORT}/api/jobs`)
  console.log(`\n   Start the worker: npm run worker`)
})

module.exports = { app, io }