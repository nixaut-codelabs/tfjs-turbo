import { mkdirSync, writeFileSync, readFileSync, existsSync } from 'fs';
import { join } from 'path';
import chalk from 'chalk';
import { Logger } from './Logger.js';
import { Server } from './Server.js';
import { Browser } from './Browser.js';
import { Benchmark } from './Benchmark.js';
import { Profiler } from './Profiler.js';
import { MemoryManager } from './managers/MemoryManager.js';
import { ModelIOManager } from './managers/ModelIOManager.js';
import { PredictManager } from './managers/PredictManager.js';
import { TrainingManager } from './managers/TrainingManager.js';
import {
    DEFAULT_OPTIONS,
    DEFAULT_CHECKPOINT_CONFIG,
    EVENT_PREFIX,
    MODEL_COMPLEXITY_THRESHOLDS,
    BACKEND_RECOMMENDATIONS
} from './constants.js';
import { generateHTML, generateTrainScript, generatePredictScript } from './templates.js';
import {
    getSystemInfo, getCpuCount, findChrome, validateOptions,
    formatBytes, formatDuration, getEffectiveMemory, getEffectiveThreads,
    needsCrossOriginIsolation, validateTrainConfig
} from './utils.js';

export class TensorFlow {
    constructor(options = {}) {
        const cpuCount = getCpuCount();

        this._options = Object.freeze({
            ...DEFAULT_OPTIONS,
            ...options
        });

        this._log = new Logger(this._options.verbose, this._options.debug);
        this._server = new Server(this._log);
        this._browser = new Browser(this._log);
        this._benchmark = new Benchmark(this._log);
        this._profiler = new Profiler();
        this._chromePath = findChrome(this._options.chromePath, this._log);
        this._ready = false;
        this._startTime = null;
        this._backendVersion = null;
        this._cpuCount = cpuCount;
        this._effectiveThreads = getEffectiveThreads(this._options.threads);
        this._effectiveMemory = getEffectiveMemory(this._options.memory);
        this._userCallbacks = {};
        this._actualBackend = this._options.backend;

        // Managers (initialized after browser)
        this._memoryManager = null;
        this._modelIOManager = null;
        this._predictManager = null;
        this._trainingManager = null;

        validateOptions(this._options, cpuCount, this._log);
    }

    async ready() {
        if (this._ready) return this;
        this._startTime = Date.now();
        this._profiler.start('initialization');

        try {
            let backend = this._options.backend;

            if (backend === 'auto') {
                backend = 'wasm';
                this._log.debug('Auto backend: will select after model analysis');
            }

            const html = generateHTML(backend, this._options.version, {
                simd: this._options.simd,
                threads: this._effectiveThreads
            });

            const needsCOI = needsCrossOriginIsolation(backend, this._options.threads);

            await this._server.start(this._options.port, html, {
                cache: this._options.cache,
                crossOriginIsolation: needsCOI,
                checkpointDir: this._options.checkpointDir
            });

            if (needsCOI) {
                this._log.debug('Cross-Origin Isolation enabled for WASM threads');
            }

            await this._browser.launch({
                headless: this._options.headless,
                chromePath: this._chromePath,
                memory: this._effectiveMemory,
                powerPreference: this._options.powerPreference,
                browserArgs: this._options.browserArgs,
                turboMode: this._options.turboMode,
                protocolTimeout: this._options.protocolTimeout,
                profileDir: this._options.profileDir
            });

            this._setupEventBridge();

            await this._browser.navigate(
                `http://localhost:${this._server.port}`,
                this._options.timeout
            );

            await this._browser.waitForTF(this._options.timeout);

            const config = {
                backend: backend,
                threads: this._effectiveThreads,
                simd: this._options.simd
            };

            const initResult = await this._browser.evaluate(async (config) => {
                try {
                    if (config.backend === 'wasm' && typeof tf.wasm !== 'undefined') {
                        if (config.threads > 1) {
                            tf.wasm.setThreadsCount(config.threads);
                        }
                    }
                    await tf.setBackend(config.backend);
                    await tf.ready();
                    return {
                        success: true,
                        backend: tf.getBackend(),
                        version: tf.version.tfjs,
                        simdSupported: typeof WebAssembly?.validate === 'function'
                    };
                } catch (e) {
                    return { success: false, error: e.message };
                }
            }, config);

            if (!initResult.success) {
                throw new Error(`Backend '${backend}' failed: ${initResult.error}`);
            }

            this._actualBackend = initResult.backend;
            this._backendVersion = initResult.version;

            // Initialize managers now that browser is ready
            this._memoryManager = new MemoryManager({
                browser: this._browser,
                log: this._log,
                leakThreshold: this._options.memoryLeakThreshold || 50
            });

            this._modelIOManager = new ModelIOManager({
                browser: this._browser,
                log: this._log,
                formatBytes: formatBytes,
                getBackendInfo: () => ({
                    backend: this._actualBackend,
                    version: this._backendVersion
                })
            });

            this._predictManager = new PredictManager({
                browser: this._browser,
                generatePredictScript: generatePredictScript
            });

            this._trainingManager = new TrainingManager({
                browser: this._browser,
                log: this._log,
                profiler: this._profiler,
                generateTrainScript: generateTrainScript,
                validateTrainConfig: validateTrainConfig,
                constants: {
                    DEFAULT_CHECKPOINT_CONFIG,
                    EVENT_PREFIX,
                    MODEL_COMPLEXITY_THRESHOLDS
                },
                onCallbacksSet: (callbacks) => {
                    this._userCallbacks = callbacks;
                },
                onBackendChanged: (backend) => {
                    this._actualBackend = backend;
                }
            });

            this._profiler.end('initialization');
            this._log.success(`Backend: ${chalk.bold(initResult.backend)} (v${initResult.version})`);
            this._ready = true;
            return this;

        } catch (err) {
            this._profiler.end('initialization');
            await this.close();
            this._log.error(`Initialization failed: ${err.message}`);
            throw err;
        }
    }

    _setupEventBridge() {
        this._browser.on('epochBegin', (e) => {
            this._userCallbacks.onEpochBegin?.(e.epoch, e.logs);
        });

        this._browser.on('epochEnd', (e) => {
            this._userCallbacks.onEpochEnd?.(e.epoch, e.logs);
        });

        this._browser.on('batchBegin', (e) => {
            this._userCallbacks.onBatchBegin?.(e.batch, e.logs);
        });

        this._browser.on('batchEnd', (e) => {
            this._userCallbacks.onBatchEnd?.(e.batch, e.logs);
        });

        this._browser.on('trainBegin', (e) => {
            this._userCallbacks.onTrainBegin?.(e.logs);
        });

        this._browser.on('trainEnd', (e) => {
            this._userCallbacks.onTrainEnd?.(e.logs);
        });
    }

    async warmup(iterations = 5) {
        if (!this._ready) await this.ready();
        this._profiler.start('warmup');

        const result = await this._browser.evaluate(async (iterations) => {
            const start = performance.now();

            for (let i = 0; i < iterations; i++) {
                tf.engine().startScope();
                const a = tf.randomNormal([100, 100]);
                const b = tf.randomNormal([100, 100]);
                const c = tf.matMul(a, b);
                await c.data();
                tf.engine().endScope();
            }

            return { time: performance.now() - start };
        }, iterations);

        this._profiler.end('warmup');
        this._log.success(`Warmup complete: ${formatDuration(result.time)}`);
        return result;
    }

    async benchmark(options = {}) {
        if (!this._ready) await this.ready();
        this._profiler.start('benchmark');

        const result = await this._benchmark.runAll(this._browser, options);

        this._profiler.end('benchmark');

        if (options.verbose !== false) {
            console.log(result.summary);
        }

        return result;
    }

    // === Training (delegated to TrainingManager) ===

    analyzeModelComplexity(config) {
        return this._trainingManager.analyzeModelComplexity(config);
    }

    async selectBestBackend(config) {
        if (!this._ready) await this.ready();
        return this._trainingManager.selectBestBackend(config);
    }

    async train(config) {
        if (!this._ready) await this.ready();
        return this._trainingManager.train(config, {
            autoBackend: this._options.backend === 'auto'
        });
    }

    async resume(config) {
        if (!this._ready) await this.ready();
        return this._trainingManager.resume(config);
    }

    // === Inference (delegated to PredictManager) ===

    async predict(modelData, inputs) {
        if (!this._ready) await this.ready();
        return this._predictManager.predict(modelData, inputs);
    }

    async *predictStream(modelData, inputs, options = {}) {
        if (!this._ready) await this.ready();
        yield* this._predictManager.predictStream(modelData, inputs, options);
    }

    // === Model IO (delegated to ModelIOManager) ===

    async summary(modelData) {
        if (!this._ready) await this.ready();
        return this._modelIOManager.summary(modelData);
    }

    async printSummary(modelData) {
        if (!this._ready) await this.ready();
        return this._modelIOManager.printSummary(modelData);
    }

    async evaluate(modelData, xTest, yTest, options = {}) {
        if (!this._ready) await this.ready();

        const { batchSize = 32, loss = 'binaryCrossentropy', metrics = ['accuracy'] } = options;

        return this._browser.evaluate(async (modelData, xTest, yTest, batchSize, loss, metrics) => {
            tf.engine().startScope();
            try {
                const weightData = new Uint8Array(modelData.weightData).buffer;
                const model = await tf.loadLayersModel(tf.io.fromMemory({
                    modelTopology: modelData.topology,
                    weightSpecs: modelData.weightSpecs,
                    weightData
                }));

                model.compile({
                    optimizer: 'adam',
                    loss: loss,
                    metrics: metrics
                });

                const xs = tf.tensor2d(xTest);
                const ys = tf.tensor2d(yTest);

                const result = await model.evaluate(xs, ys, { batchSize });

                const evalMetrics = {};
                const metricNames = ['loss', ...metrics];

                if (Array.isArray(result)) {
                    for (let i = 0; i < result.length; i++) {
                        evalMetrics[metricNames[i]] = await result[i].data().then(d => d[0]);
                        result[i].dispose();
                    }
                } else {
                    evalMetrics.loss = await result.data().then(d => d[0]);
                    result.dispose();
                }

                xs.dispose();
                ys.dispose();
                model.dispose();

                return evalMetrics;
            } finally {
                tf.engine().endScope();
            }
        }, modelData, xTest, yTest, batchSize, loss, metrics);
    }

    async run(code, ...args) {
        if (!this._ready) await this.ready();

        const autoScope = this._options.autoScope;
        const codeStr = typeof code === 'function' ? `(${code.toString()})` : code;

        return this._browser.evaluate(async (codeStr, args, autoScope) => {
            if (autoScope) tf.engine().startScope();
            try {
                const fn = eval(codeStr);
                // Pass { tf } object for consistent destructuring API
                return await fn({ tf }, ...args);
            } finally {
                if (autoScope) tf.engine().endScope();
            }
        }, codeStr, args, autoScope);
    }

    save(modelData, path = './model') {
        return this._modelIOManager.save(modelData, path);
    }

    load(path) {
        return this._modelIOManager.load(path);
    }

    async getInfo() {
        if (!this._ready) await this.ready();

        const info = await this._browser.evaluate(async () => {
            const base = {
                backend: tf.getBackend(),
                version: tf.version.tfjs,
                memory: tf.memory(),
                flags: tf.env().getFlags()
            };

            if (tf.getBackend() === 'webgpu' && navigator.gpu) {
                try {
                    const adapter = await navigator.gpu.requestAdapter();
                    if (adapter) {
                        const info = await adapter.requestAdapterInfo();
                        base.webgpu = {
                            vendor: info.vendor,
                            architecture: info.architecture,
                            device: info.device,
                            description: info.description
                        };
                    }
                } catch { }
            }

            return base;
        });

        info.uptime = this._startTime ? Date.now() - this._startTime : 0;
        info.actualBackend = this._actualBackend;

        return info;
    }

    getProfile() {
        return {
            entries: this._profiler.getEntries(),
            summary: this._profiler.getSummary()
        };
    }

    async setFlag(name, value) {
        if (!this._ready) await this.ready();
        await this._browser.evaluate((n, v) => tf.env().set(n, v), name, value);
        this._log.debug(`Flag: ${name} = ${value}`);
    }

    async disposeAll() {
        if (!this._ready) return;
        await this._browser.evaluate(() => {
            tf.disposeVariables();
            tf.engine().reset();
        });
        this._log.debug('All tensors and variables disposed');
    }

    async tidy(fn) {
        if (!this._ready) await this.ready();
        const codeStr = typeof fn === 'function' ? `(${fn.toString()})` : fn;
        return this._browser.evaluate(async (codeStr) => {
            return tf.tidy(() => {
                const fn = eval(codeStr);
                return fn({ tf });
            });
        }, codeStr);
    }

    async close() {
        const duration = this._startTime ? Date.now() - this._startTime : 0;
        await this._browser.close();
        this._server.close();
        this._ready = false;
        this._userCallbacks = {};
        if (duration > 0) this._log.debug(`Session: ${formatDuration(duration)}`);
    }

    getOptions() {
        return { ...this._options };
    }

    isReady() {
        return this._ready;
    }

    getActualBackend() {
        return this._actualBackend;
    }

    // === Memory Management (delegated to MemoryManager) ===

    async trackMemory(label = '') {
        if (!this._ready) return null;
        return this._memoryManager.trackMemory(label);
    }

    getMemoryReport() {
        if (!this._memoryManager) return { entries: [], summary: null };
        return this._memoryManager.getMemoryReport();
    }

    clearMemoryLog() {
        if (this._memoryManager) this._memoryManager.clearMemoryLog();
    }

    async checkMemoryLeak() {
        if (!this._memoryManager) return { checked: false, reason: 'Not initialized' };
        return this._memoryManager.checkMemoryLeak();
    }

    static getSystemInfo() {
        return getSystemInfo();
    }
}

export default TensorFlow;
