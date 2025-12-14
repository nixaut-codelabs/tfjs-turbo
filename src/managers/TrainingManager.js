/**
 * TrainingManager - Model training operations
 * 
 * Extracted from TensorFlow.js for clean separation of concerns.
 * Uses dependency injection - no circular imports.
 * 
 * Note: This manager handles the heavy lifting of training,
 * but TensorFlow.js remains the facade that coordinates callbacks
 * and state updates.
 */

export class TrainingManager {
    /**
     * @param {Object} deps - Dependencies
     * @param {Object} deps.browser - Browser instance for evaluate()
     * @param {Object} deps.log - Logger instance
     * @param {Object} deps.profiler - Profiler instance
     * @param {Function} deps.generateTrainScript - Script generator function
     * @param {Function} deps.validateTrainConfig - Config validation function
     * @param {Object} deps.constants - Constants (DEFAULT_CHECKPOINT_CONFIG, EVENT_PREFIX, MODEL_COMPLEXITY_THRESHOLDS)
     * @param {Function} deps.onCallbacksSet - Callback when user callbacks are set
     * @param {Function} deps.onBackendChanged - Callback when backend is auto-selected
     */
    constructor(deps) {
        this._browser = deps.browser;
        this._log = deps.log;
        this._profiler = deps.profiler;
        this._generateTrainScript = deps.generateTrainScript;
        this._validateTrainConfig = deps.validateTrainConfig;
        this._constants = deps.constants;
        this._onCallbacksSet = deps.onCallbacksSet || (() => { });
        this._onBackendChanged = deps.onBackendChanged || (() => { });
    }

    /**
     * Analyze model complexity for auto-backend selection
     * @param {Object} config - Training config
     * @returns {Object} Complexity analysis
     */
    analyzeModelComplexity(config) {
        const layers = config.layers || [];
        const data = config.data || {};
        const fit = config.fit || {};

        let estimatedParams = 0;
        let prevUnits = data.features || 10;
        let hasConv = false;
        let hasLSTM = false;

        for (const layer of layers) {
            if (layer.type === 'dense') {
                estimatedParams += prevUnits * (layer.units || 32);
                prevUnits = layer.units || 32;
            } else if (layer.type === 'conv2d' || layer.type === 'conv1d') {
                hasConv = true;
                const kernelSize = layer.kernelSize || 3;
                const filters = layer.filters || 32;
                estimatedParams += kernelSize * kernelSize * prevUnits * filters;
                prevUnits = filters;
            } else if (layer.type === 'lstm' || layer.type === 'gru') {
                hasLSTM = true;
                const units = layer.units || 32;
                estimatedParams += 4 * ((prevUnits + units) * units);
                prevUnits = units;
            }
        }

        const batchSize = fit.batchSize || 32;
        const samples = data.samples || 100;
        const epochs = fit.epochs || 10;

        const workload = estimatedParams * samples * epochs / 1000000;

        let recommendation;
        const thresholds = this._constants.MODEL_COMPLEXITY_THRESHOLDS;

        if (estimatedParams < thresholds.smallParams && batchSize <= thresholds.smallBatch) {
            recommendation = 'wasm';
        } else if (estimatedParams < thresholds.mediumParams && !hasConv) {
            recommendation = 'wasm';
        } else if (hasConv || hasLSTM || estimatedParams >= thresholds.mediumParams) {
            recommendation = 'webgpu';
        } else {
            recommendation = 'webgl';
        }

        return {
            estimatedParams,
            batchSize,
            samples,
            epochs,
            workload,
            hasConv,
            hasLSTM,
            recommendation
        };
    }

    /**
     * Auto-select best backend based on model complexity
     * @param {Object} config - Training config
     * @returns {Object} Selection result
     */
    async selectBestBackend(config) {
        const analysis = this.analyzeModelComplexity(config);

        this._log.debug(`Model analysis: ${analysis.estimatedParams.toLocaleString()} params, workload: ${analysis.workload.toFixed(2)}M ops`);
        this._log.debug(`Recommendation: ${analysis.recommendation}`);

        const available = await this._browser.evaluate(async () => {
            const backends = [];
            try {
                await tf.setBackend('webgpu');
                await tf.ready();
                backends.push('webgpu');
            } catch { }
            try {
                await tf.setBackend('webgl');
                await tf.ready();
                backends.push('webgl');
            } catch { }
            try {
                await tf.setBackend('wasm');
                await tf.ready();
                backends.push('wasm');
            } catch { }
            backends.push('cpu');
            return backends;
        });

        let selected = analysis.recommendation;
        if (!available.includes(selected)) {
            selected = available[0];
            this._log.warn(`${analysis.recommendation} not available, using ${selected}`);
        }

        await this._browser.evaluate(async (backend) => {
            await tf.setBackend(backend);
            await tf.ready();
        }, selected);

        // Notify TensorFlow about backend change
        this._onBackendChanged(selected);
        this._log.success(`Auto-selected backend: ${selected}`);

        return { selected, analysis, available };
    }

    /**
     * Train a model
     * @param {Object} config - Training configuration
     * @param {Object} options - Additional options
     * @param {boolean} options.autoBackend - Should auto-select backend
     * @returns {Object} Training result
     */
    async train(config, options = {}) {
        this._profiler.start('training');

        this._validateTrainConfig(config);

        if (options.autoBackend) {
            await this.selectBestBackend(config);
        }

        if (config.callbacks) {
            this._onCallbacksSet(config.callbacks);
        }

        const checkpoint = {
            ...this._constants.DEFAULT_CHECKPOINT_CONFIG,
            ...(config.checkpoint || {})
        };

        const trainConfig = {
            ...config,
            checkpoint,
            eventPrefix: this._constants.EVENT_PREFIX
        };

        const trainScript = this._generateTrainScript();

        const result = await this._browser.evaluate(async (config, trainScript) => {
            tf.engine().startScope();
            try {
                eval(trainScript);
                return await trainModel(config);
            } finally {
                tf.engine().endScope();
            }
        }, trainConfig, trainScript);

        this._profiler.end('training');
        return result;
    }

    /**
     * Resume training from checkpoint
     * @param {Object} config - Training configuration
     * @returns {Object} Training result
     */
    async resume(config) {
        const checkpointKey = config.checkpoint?.key || this._constants.DEFAULT_CHECKPOINT_CONFIG.key;

        const checkpointInfo = await this._browser.evaluate(async (key) => {
            const models = await tf.io.listModels();
            const idbKey = `indexeddb://${key}`;

            if (models[idbKey]) {
                const epochMeta = localStorage.getItem(`turbo-ckpt-epoch-${key}`);
                return {
                    exists: true,
                    epoch: epochMeta ? parseInt(epochMeta, 10) : 0,
                    savedAt: models[idbKey].dateSaved
                };
            }
            return { exists: false };
        }, checkpointKey);

        if (!checkpointInfo.exists) {
            this._log.warn(`No checkpoint found for key: ${checkpointKey}, starting fresh`);
            return this.train(config, { autoBackend: false });
        }

        this._log.success(`Resuming from epoch ${checkpointInfo.epoch + 1}`);

        const resumeConfig = {
            ...config,
            fit: {
                ...config.fit,
                initialEpoch: checkpointInfo.epoch
            },
            checkpoint: {
                ...config.checkpoint,
                resume: true
            }
        };

        return this.train(resumeConfig, { autoBackend: false });
    }
}

export default TrainingManager;
