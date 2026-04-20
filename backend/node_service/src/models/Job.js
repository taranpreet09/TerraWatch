const mongoose = require('mongoose')

const JobSchema = new mongoose.Schema({
  jobId: { type: String, required: true, unique: true, index: true },

  // Input parameters
  region: {
    type: { type: String, default: 'Polygon' },
    coordinates: [[[Number]]]
  },
  yearA:        { type: Number, required: true },
  yearB:        { type: Number, required: true },
  analysisType: {
    type:    String,
    enum:    ['vegetation', 'deforestation', 'water', 'urban', 'landuse'],
    default: 'vegetation',
  },

  // Job lifecycle
  status: {
    type:    String,
    enum:    ['queued', 'fetching', 'detecting', 'predicting', 'complete', 'failed'],
    default: 'queued',
  },
  progress: { type: Number, default: 0 },
  message:  { type: String, default: '' },
  error:    { type: String, default: null },

  // Results
  results: {
    changedPct:       Number,
    trend:            String,
    meanNdvi:         Number,   // kept as "meanNdvi" for backwards compat — actually stores the primary index value
    primaryIndex:     Number,   // same value, explicit name
    indexLabel:       String,   // e.g. "NDWI", "NDBI", "NDVI"
    analysisType:     String,   // echoed into results for frontend convenience
    predictedYear:    Number,
    changeMaskPath:   String,
    changeProbPath:   String,
    predictedPath:    String,
    changeHeatmapUrl: String,
  },

  createdAt:   { type: Date, default: Date.now },
  completedAt: { type: Date, default: null },
}, { timestamps: true })

module.exports = mongoose.model('Job', JobSchema)