/**
 * PredictManager - Model inference operations
 * 
 * Extracted from TensorFlow.js for clean separation of concerns.
 * Uses dependency injection - no circular imports.
 */

export class PredictManager {
    /**
     * @param {Object} deps - Dependencies
     * @param {Object} deps.browser - Browser instance for evaluate()
     * @param {Function} deps.generatePredictScript - Script generator function
     */
    constructor(deps) {
        this._browser = deps.browser;
        this._generatePredictScript = deps.generatePredictScript;
    }

    /**
     * Run prediction on model
     * @param {Object} modelData - Model data with topology and weights
     * @param {Array} inputs - Input data array
     * @returns {Array} Predictions
     */
    async predict(modelData, inputs) {
        if (!Array.isArray(inputs) || inputs.length === 0) {
            throw new Error('inputs must be a non-empty array');
        }

        const predictScript = this._generatePredictScript();

        return this._browser.evaluate(async (modelData, inputs, predictScript) => {
            tf.engine().startScope();
            try {
                eval(predictScript);
                return await predict(modelData, inputs);
            } finally {
                tf.engine().endScope();
            }
        }, modelData, inputs, predictScript);
    }

    /**
     * Stream predictions in batches (async generator)
     * @param {Object} modelData - Model data
     * @param {Array} inputs - Input data array
     * @param {Object} options - Options
     * @param {number} options.batchSize - Batch size (default: 32)
     * @yields {Object} Batch result with predictions and progress
     */
    async *predictStream(modelData, inputs, options = {}) {
        if (!Array.isArray(inputs) || inputs.length === 0) {
            return; // Empty input, yield nothing
        }

        const batchSize = options.batchSize || 32;
        const totalBatches = Math.ceil(inputs.length / batchSize);

        for (let i = 0; i < totalBatches; i++) {
            const start = i * batchSize;
            const end = Math.min(start + batchSize, inputs.length);
            const batch = inputs.slice(start, end);

            const predictions = await this.predict(modelData, batch);

            yield {
                batchIndex: i,
                totalBatches,
                predictions,
                progress: (i + 1) / totalBatches
            };
        }
    }
}

export default PredictManager;
