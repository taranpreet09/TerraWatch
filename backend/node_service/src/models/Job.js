const mongoose = require('mongoose')

const JobSchema = new mongoose.Schema({
  jobId: { type: String, required: true, unique: true, index: true },

  // Input parameters
  region: {
    type: { type: String, default: 'Polygon' },
    coordinates: [[[ Number ]]]   // GeoJSON polygon
  },
  yearA:  { type: Number, required: true },
  yearB:  { type: Number, required: true },

  // Job lifecycle
  status: {
    type: String,
    enum: ['queued', 'fetching', 'detecting', 'predicting', 'complete', 'failed'],
    default: 'queued'
  },
  progress:  { type: Number, default: 0 },   // 0-100
  message:   { type: String, default: '' },
  error:     { type: String, default: null },

  // Results
  results: {
    changedPct:       Number,
    trend:            String,
    meanNdvi:         Number,
    predictedYear:    Number,
    // Store array paths on disk (arrays too big for MongoDB)
    changeMaskPath:   String,
    changeProbPath:   String,
    predictedPath:    String,
    changeHeatmapUrl: String,   // URL to heatmap PNG served via /results
  },

  createdAt:   { type: Date, default: Date.now },
  completedAt: { type: Date, default: null },
}, { timestamps: true })

module.exports = mongoose.model('Job', JobSchema)