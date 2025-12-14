import chalk from 'chalk';
import {
    TensorFlow,
    Logger,
    Profiler,
    Benchmark,
    getSystemInfo,
    getCpuCount,
    getSystemMemory,
    formatBytes,
    formatDuration,
    normalize,
    trainTestSplit,
    shuffleArray,
    batchGenerator,
    oneHotEncode,
    argMax,
    accuracy,
    confusionMatrix,
    classificationReport,
    createEarlyStopping,
    createLearningRateScheduler,
    createProgressCallback,
    VALID_BACKENDS,
    LAYER_TYPES,
    OPTIMIZERS,
    DEFAULT_OPTIONS
} from './src/index.js';

class MaxTestSuite {
    constructor() {
        this.passed = 0;
        this.failed = 0;
        this.skipped = 0;
        this.startTime = Date.now();
        this.tf = null;
        this.trainedModel = null;
        this.testResults = [];
    }

    log = {
        banner: (text) => console.log('\n' + chalk.bgCyan.black.bold(` ${text} `) + '\n'),
        header: (text) => console.log('\n' + chalk.cyan.bold(`━━━ ${text} ━━━`)),
        success: (text) => { console.log(chalk.green('  ✓'), text); },
        fail: (text) => { console.log(chalk.red('  ✗'), text); },
        skip: (text) => { console.log(chalk.yellow('  ⊘'), chalk.gray(text)); },
        info: (label, value) => console.log(chalk.gray(`  ${label}:`), chalk.white(value)),
        warn: (text) => console.log(chalk.yellow('  ⚠'), chalk.yellow(text)),
        divider: () => console.log(chalk.gray('─'.repeat(60)))
    };

    pass(name, duration = null) {
        const durationStr = duration ? chalk.gray(` (${duration.toFixed(2)}ms)`) : '';
        this.log.success(name + durationStr);
        this.passed++;
        this.testResults.push({ name, status: 'passed', duration });
    }

    fail(name, error) {
        this.log.fail(`${name}: ${error}`);
        this.failed++;
        this.testResults.push({ name, status: 'failed', error });
    }

    skip(name, reason) {
        this.log.skip(`${name}: ${reason}`);
        this.skipped++;
        this.testResults.push({ name, status: 'skipped', reason });
    }

    async measure(name, fn) {
        const start = performance.now();
        try {
            await fn();
            this.pass(name, performance.now() - start);
        } catch (e) {
            this.fail(name, e.message);
        }
    }

    async run() {
        this.log.banner('tfjs-turbo Maximum Test Suite');

        console.log(chalk.gray('  Testing every feature for production release\n'));

        await this.testExports();
        await this.testConstants();
        await this.testUtilityFunctions();
        await this.testDataUtilities();
        await this.testLoggerClass();
        await this.testProfilerClass();
        await this.testCallbackFactories();
        await this.testValidation();
        await this.testBackendInitialization();
        await this.testWarmup();
        await this.testModelTraining();
        await this.testModelSummary();
        await this.testModelSaveLoad();
        await this.testInference();
        await this.testEvaluation();
        await this.testCustomCodeExecution();
        await this.testMemoryManagement();
        await this.testEnvironmentFlags();
        await this.testEdgeCases();
        await this.testCleanup();

        this.printFinalReport();
    }

    async testExports() {
        this.log.header('Module Exports');

        await this.measure('TensorFlow class exported', async () => {
            if (typeof TensorFlow !== 'function') throw new Error('Not a class');
        });

        await this.measure('Logger class exported', async () => {
            if (typeof Logger !== 'function') throw new Error('Not a class');
        });

        await this.measure('Profiler class exported', async () => {
            if (typeof Profiler !== 'function') throw new Error('Not a class');
        });

        await this.measure('Benchmark class exported', async () => {
            if (typeof Benchmark !== 'function') throw new Error('Not a class');
        });

        await this.measure('Utility functions exported', async () => {
            const fns = [getSystemInfo, getCpuCount, getSystemMemory, formatBytes, formatDuration];
            for (const fn of fns) {
                if (typeof fn !== 'function') throw new Error('Missing utility function');
            }
        });

        await this.measure('Data utilities exported', async () => {
            const fns = [normalize, trainTestSplit, shuffleArray, batchGenerator, oneHotEncode, argMax, accuracy, confusionMatrix, classificationReport];
            for (const fn of fns) {
                if (typeof fn !== 'function') throw new Error('Missing data utility');
            }
        });

        await this.measure('Callback factories exported', async () => {
            const fns = [createEarlyStopping, createLearningRateScheduler, createProgressCallback];
            for (const fn of fns) {
                if (typeof fn !== 'function') throw new Error('Missing callback factory');
            }
        });
    }

    async testConstants() {
        this.log.header('Constants');

        await this.measure('VALID_BACKENDS defined', async () => {
            if (!VALID_BACKENDS.includes('wasm')) throw new Error('Missing wasm');
            if (!VALID_BACKENDS.includes('webgl')) throw new Error('Missing webgl');
            if (!VALID_BACKENDS.includes('webgpu')) throw new Error('Missing webgpu');
            if (!VALID_BACKENDS.includes('cpu')) throw new Error('Missing cpu');
        });

        await this.measure('LAYER_TYPES defined', async () => {
            if (!LAYER_TYPES.includes('dense')) throw new Error('Missing dense');
            if (!LAYER_TYPES.includes('conv2d')) throw new Error('Missing conv2d');
        });

        await this.measure('OPTIMIZERS defined', async () => {
            if (!OPTIMIZERS.includes('adam')) throw new Error('Missing adam');
            if (!OPTIMIZERS.includes('sgd')) throw new Error('Missing sgd');
        });

        await this.measure('DEFAULT_OPTIONS defined', async () => {
            if (!DEFAULT_OPTIONS.backend) throw new Error('Missing backend');
        });
    }

    async testUtilityFunctions() {
        this.log.header('Utility Functions');

        await this.measure('getSystemInfo()', async () => {
            const info = getSystemInfo();
            if (!info.runtime) throw new Error('Missing runtime');
            if (!info.cpus) throw new Error('Missing cpus');
            if (!info.memory) throw new Error('Missing memory');
            if (!info.platform) throw new Error('Missing platform');
            if (!info.arch) throw new Error('Missing arch');
            if (!info.cpuModel) throw new Error('Missing cpuModel');
            this.log.info('Runtime', `${info.runtime} ${info.version}`);
            this.log.info('CPU', `${info.cpuModel} (${info.cpus} threads)`);
        });

        await this.measure('getCpuCount()', async () => {
            const count = getCpuCount();
            if (typeof count !== 'number' || count < 1) throw new Error('Invalid CPU count');
        });

        await this.measure('getSystemMemory()', async () => {
            const mem = getSystemMemory();
            if (typeof mem !== 'number' || mem < 100) throw new Error('Invalid memory');
        });

        await this.measure('formatBytes()', async () => {
            if (formatBytes(500) !== '500 B') throw new Error('500 B failed');
            if (formatBytes(1024) !== '1.0 KB') throw new Error('1 KB failed');
            if (formatBytes(1024 * 1024) !== '1.00 MB') throw new Error('1 MB failed');
        });

        await this.measure('formatDuration()', async () => {
            if (formatDuration(500) !== '500ms') throw new Error('500ms failed');
            if (formatDuration(1500) !== '1.50s') throw new Error('1.5s failed');
        });
    }

    async testDataUtilities() {
        this.log.header('Data Utilities');

        await this.measure('normalize() minmax', async () => {
            const result = normalize([[0, 100], [50, 200], [100, 300]], { method: 'minmax' });
            if (result[0][0] !== 0 || result[2][0] !== 1) throw new Error('Minmax failed');
        });

        await this.measure('normalize() zscore', async () => {
            const result = normalize([1, 2, 3, 4, 5], { method: 'zscore' });
            const mean = result.reduce((a, b) => a + b, 0) / result.length;
            if (Math.abs(mean) > 0.0001) throw new Error('Zscore mean != 0');
        });

        await this.measure('normalize() maxabs', async () => {
            const result = normalize([-50, 0, 100], { method: 'maxabs' });
            if (result[2] !== 1) throw new Error('Maxabs failed');
        });

        await this.measure('trainTestSplit() default', async () => {
            const x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            const y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
            const split = trainTestSplit(x, y, { testSize: 0.2, shuffle: false });
            if (split.xTrain.length !== 8) throw new Error('Train size wrong');
            if (split.xTest.length !== 2) throw new Error('Test size wrong');
        });

        await this.measure('trainTestSplit() with shuffle', async () => {
            const x = Array.from({ length: 100 }, (_, i) => i);
            const y = Array.from({ length: 100 }, (_, i) => i % 2);
            const split = trainTestSplit(x, y, { testSize: 0.3, shuffle: true, seed: 42 });
            if (split.xTrain.length !== 70) throw new Error('Shuffled train size wrong');
        });

        await this.measure('shuffleArray() deterministic', async () => {
            const arr1 = shuffleArray([1, 2, 3, 4, 5], 42);
            const arr2 = shuffleArray([1, 2, 3, 4, 5], 42);
            if (JSON.stringify(arr1) !== JSON.stringify(arr2)) throw new Error('Seed not deterministic');
        });

        await this.measure('batchGenerator()', async () => {
            const x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            const y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
            const gen = batchGenerator(x, y, 3);
            let count = 0;
            for (const batch of gen) { count++; }
            if (count !== 4) throw new Error('Batch count wrong');
        });

        await this.measure('oneHotEncode()', async () => {
            const encoded = oneHotEncode([0, 1, 2, 1, 0], 3);
            if (encoded[0][0] !== 1 || encoded[1][1] !== 1 || encoded[2][2] !== 1) throw new Error('Encoding wrong');
        });

        await this.measure('argMax()', async () => {
            if (argMax([0.1, 0.9, 0.3]) !== 1) throw new Error('ArgMax wrong');
            if (argMax([0.5, 0.2, 0.8]) !== 2) throw new Error('ArgMax wrong');
        });

        await this.measure('accuracy()', async () => {
            const preds = [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3]];
            const labels = [[1, 0], [0, 1], [1, 0]];
            if (accuracy(preds, labels) !== 1) throw new Error('Accuracy wrong');
        });

        await this.measure('confusionMatrix()', async () => {
            const cm = confusionMatrix([0, 1, 0, 1], [0, 1, 1, 0], 2);
            if (cm[0][0] !== 1 || cm[1][1] !== 1) throw new Error('CM diagonal wrong');
        });

        await this.measure('classificationReport()', async () => {
            const report = classificationReport([0, 1, 0, 1], [0, 1, 1, 0], 2);
            if (report.length !== 2) throw new Error('Report length wrong');
            if (typeof report[0].precision !== 'number') throw new Error('Missing precision');
        });
    }

    async testLoggerClass() {
        this.log.header('Logger Class');

        await this.measure('Logger instantiation', async () => {
            const logger = new Logger(true, true);
            if (!logger) throw new Error('Failed');
        });

        await this.measure('Logger methods exist', async () => {
            const logger = new Logger();
            const methods = ['info', 'success', 'warn', 'error', 'debug', 'browser', 'metric', 'table', 'divider', 'header', 'banner'];
            for (const m of methods) {
                if (typeof logger[m] !== 'function') throw new Error(`Missing ${m}`);
            }
        });

        await this.measure('Logger setVerbose/setDebug', async () => {
            const logger = new Logger();
            logger.setVerbose(true);
            logger.setDebug(true);
        });
    }

    async testProfilerClass() {
        this.log.header('Profiler Class');

        await this.measure('Profiler instantiation', async () => {
            const profiler = new Profiler();
            if (!profiler) throw new Error('Failed');
        });

        await this.measure('Profiler start/end', async () => {
            const profiler = new Profiler();
            profiler.start('test');
            await new Promise(r => setTimeout(r, 10));
            const entry = profiler.end('test');
            if (!entry || entry.duration < 5) throw new Error('Duration too short');
        });

        await this.measure('Profiler measure()', async () => {
            const profiler = new Profiler();
            const { result, profile } = await profiler.measure('test', async () => {
                await new Promise(r => setTimeout(r, 10));
                return 42;
            });
            if (result !== 42) throw new Error('Result wrong');
            if (!profile || profile.duration < 5) throw new Error('Profile wrong');
        });

        await this.measure('Profiler getEntries/getSummary', async () => {
            const profiler = new Profiler();
            profiler.start('a'); profiler.end('a');
            profiler.start('a'); profiler.end('a');
            const entries = profiler.getEntries();
            const summary = profiler.getSummary();
            if (entries.length !== 2) throw new Error('Entries wrong');
            if (summary.a.count !== 2) throw new Error('Summary count wrong');
        });

        await this.measure('Profiler clear()', async () => {
            const profiler = new Profiler();
            profiler.start('a'); profiler.end('a');
            profiler.clear();
            if (profiler.getEntries().length !== 0) throw new Error('Clear failed');
        });
    }

    async testCallbackFactories() {
        this.log.header('Callback Factories');

        await this.measure('createEarlyStopping() basic', async () => {
            const es = createEarlyStopping({ patience: 2 });
            es.onEpochEnd(0, { val_loss: 1.0 });
            es.onEpochEnd(1, { val_loss: 0.9 });
            const r = es.onEpochEnd(2, { val_loss: 1.0 });
            if (r.stop) throw new Error('Stopped too early');
            const r2 = es.onEpochEnd(3, { val_loss: 1.1 });
            if (!r2.stop) throw new Error('Should have stopped');
        });

        await this.measure('createEarlyStopping() getState()', async () => {
            const es = createEarlyStopping();
            es.onEpochEnd(0, { val_loss: 0.5 });
            const state = es.getState();
            if (state.bestValue !== 0.5) throw new Error('BestValue wrong');
        });

        await this.measure('createLearningRateScheduler() step', async () => {
            const lr = createLearningRateScheduler({ schedule: 'step', initialLR: 0.1, decayRate: 0.5, decaySteps: 10 });
            if (lr(0) !== 0.1) throw new Error('Epoch 0 wrong');
            if (lr(10) !== 0.05) throw new Error('Epoch 10 wrong');
            if (lr(20) !== 0.025) throw new Error('Epoch 20 wrong');
        });

        await this.measure('createLearningRateScheduler() exponential', async () => {
            const lr = createLearningRateScheduler({ schedule: 'exponential', initialLR: 1, decayRate: 0.9 });
            if (Math.abs(lr(1) - 0.9) > 0.001) throw new Error('Exp decay wrong');
        });

        await this.measure('createLearningRateScheduler() cosine', async () => {
            const lr = createLearningRateScheduler({ schedule: 'cosine', initialLR: 1, decaySteps: 100 });
            if (lr(50) < 0.4 || lr(50) > 0.6) throw new Error('Cosine midpoint wrong');
        });

        await this.measure('createLearningRateScheduler() linear', async () => {
            const lr = createLearningRateScheduler({ schedule: 'linear', initialLR: 1, decaySteps: 100 });
            if (lr(50) !== 0.5) throw new Error('Linear midpoint wrong');
        });

        await this.measure('createLearningRateScheduler() warmup', async () => {
            const lr = createLearningRateScheduler({ schedule: 'step', initialLR: 0.1, warmupEpochs: 5, decaySteps: 10 });
            if (Math.abs(lr(0) - 0.02) > 0.0001) throw new Error('Warmup epoch 0 wrong');
            if (Math.abs(lr(5) - 0.1) > 0.0001) throw new Error('After warmup wrong');
        });

        await this.measure('createProgressCallback()', async () => {
            let epochStarted = false;
            let epochEnded = false;
            const cb = createProgressCallback({
                onEpochStart: () => { epochStarted = true; },
                onEpochEnd: () => { epochEnded = true; }
            });
            cb.onEpochBegin(0, {});
            cb.onEpochEnd(0, {});
            if (!epochStarted || !epochEnded) throw new Error('Callbacks not called');
        });
    }

    async testValidation() {
        this.log.header('Input Validation');

        await this.measure('Invalid backend throws', async () => {
            try {
                new TensorFlow({ backend: 'invalid' });
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('Invalid backend')) throw e;
            }
        });

        await this.measure('Invalid port throws', async () => {
            try {
                new TensorFlow({ port: 99999 });
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('Invalid port')) throw e;
            }
        });

        await this.measure('Invalid powerPreference throws', async () => {
            try {
                new TensorFlow({ powerPreference: 'turbo' });
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('Invalid powerPreference')) throw e;
            }
        });

        await this.measure('Excess threads shows warning', async () => {
            const tf = new TensorFlow({ threads: 9999, backend: 'wasm' });
            if (!tf) throw new Error('Failed');
        });

        await this.measure('TensorFlow.getSystemInfo() static', async () => {
            const info = TensorFlow.getSystemInfo();
            if (!info.runtime) throw new Error('Missing runtime');
        });
    }

    async testBackendInitialization() {
        this.log.header('Backend Initialization');

        await this.measure('TensorFlow instantiation', async () => {
            this.tf = new TensorFlow({
                backend: 'wasm',
                version: 'latest',
                verbose: true,
                simd: true,
                threads: getCpuCount()
            });
            if (!this.tf) throw new Error('Failed');
        });

        await this.measure('ready()', async () => {
            await this.tf.ready();
            if (!this.tf.isReady()) throw new Error('Not ready');
        });

        await this.measure('getInfo()', async () => {
            const info = await this.tf.getInfo();
            if (info.backend !== 'wasm') throw new Error('Wrong backend');
            if (!info.version) throw new Error('No version');
            this.log.info('Backend', info.backend);
            this.log.info('Version', info.version);
        });

        await this.measure('getOptions()', async () => {
            const opts = this.tf.getOptions();
            if (opts.backend !== 'wasm') throw new Error('Wrong backend in options');
        });

        await this.measure('isReady()', async () => {
            if (!this.tf.isReady()) throw new Error('Should be ready');
        });
    }

    async testWarmup() {
        this.log.header('Warmup');

        await this.measure('warmup() default', async () => {
            const result = await this.tf.warmup();
            if (typeof result.time !== 'number') throw new Error('No time');
            this.log.info('Warmup time', formatDuration(result.time));
        });

        await this.measure('warmup() custom iterations', async () => {
            const result = await this.tf.warmup(3);
            if (result.time <= 0) throw new Error('Invalid time');
        });
    }

    async testModelTraining() {
        this.log.header('Model Training');

        await this.measure('train() binary classification', async () => {
            const result = await this.tf.train({
                layers: [
                    { type: 'dense', units: 64, activation: 'relu', inputShape: [10] },
                    { type: 'dropout', rate: 0.2 },
                    { type: 'dense', units: 32, activation: 'relu' },
                    { type: 'batchNormalization' },
                    { type: 'dense', units: 1, activation: 'sigmoid' }
                ],
                compile: {
                    optimizer: 'adam',
                    loss: 'binaryCrossentropy',
                    learningRate: 0.01,
                    metrics: ['accuracy']
                },
                data: { samples: 500, features: 10, type: 'binary' },
                fit: { epochs: 5, batchSize: 32, validationSplit: 0.2, verbose: true }
            });

            if (!result.history) throw new Error('No history');
            if (!result.model) throw new Error('No model');
            if (result.time <= 0) throw new Error('Invalid time');

            this.trainedModel = result.model;
            this.log.info('Time', formatDuration(result.time));
            this.log.info('Final Loss', result.history.loss.at(-1).toFixed(4));
            this.log.info('Model Size', formatBytes(result.modelSize));
        });

        await this.measure('train() multiclass classification', async () => {
            const result = await this.tf.train({
                layers: [
                    { type: 'dense', units: 32, activation: 'relu', inputShape: [5] },
                    { type: 'dense', units: 10, activation: 'softmax' }
                ],
                compile: { optimizer: 'adam', loss: 'categoricalCrossentropy' },
                data: { samples: 200, features: 5, type: 'multiclass', numClasses: 10 },
                fit: { epochs: 3, verbose: false }
            });
            if (!result.model) throw new Error('No model');
        });

        await this.measure('train() regression', async () => {
            const result = await this.tf.train({
                layers: [
                    { type: 'dense', units: 16, activation: 'relu', inputShape: [3] },
                    { type: 'dense', units: 1, activation: 'linear' }
                ],
                compile: { optimizer: 'sgd', loss: 'meanSquaredError', learningRate: 0.001 },
                data: { samples: 100, features: 3, type: 'regression' },
                fit: { epochs: 3, verbose: false }
            });
            if (!result.model) throw new Error('No model');
        });

        await this.measure('train() validation errors', async () => {
            try {
                await this.tf.train({ layers: [], data: {} });
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('layers')) throw e;
            }
        });
    }

    async testModelSummary() {
        this.log.header('Model Summary');

        await this.measure('summary()', async () => {
            const summary = await this.tf.summary(this.trainedModel);
            if (!summary.layers || summary.layers.length === 0) throw new Error('No layers');
            if (typeof summary.totalParams !== 'number') throw new Error('No totalParams');
            if (typeof summary.trainableParams !== 'number') throw new Error('No trainableParams');
        });

        await this.measure('printSummary()', async () => {
            const summary = await this.tf.printSummary(this.trainedModel);
            if (summary.totalParams <= 0) throw new Error('No params');
        });
    }

    async testModelSaveLoad() {
        this.log.header('Model Save/Load');

        await this.measure('save()', async () => {
            const result = this.tf.save(this.trainedModel, './max_test_model');
            if (!result.modelPath) throw new Error('No modelPath');
            if (!result.weightsPath) throw new Error('No weightsPath');
            if (result.size <= 0) throw new Error('Invalid size');
        });

        await this.measure('load()', async () => {
            const model = await this.tf.load('./max_test_model');
            if (!model.topology) throw new Error('No topology');
            if (!model.weightSpecs) throw new Error('No weightSpecs');
            if (!model.weightData) throw new Error('No weightData');
            if (!model.meta) throw new Error('No meta');
            this.log.info('Backend (saved)', model.meta.backend);
            this.log.info('Generator', model.meta.generatedBy);
        });

        await this.measure('save() validation', async () => {
            try {
                this.tf.save(null, './test');
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('Invalid')) throw e;
            }
        });

        await this.measure('load() nonexistent', async () => {
            try {
                await this.tf.load('./nonexistent_path_12345');
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('Not found')) throw e;
            }
        });
    }

    async testInference() {
        this.log.header('Inference');

        await this.measure('predict() single input', async () => {
            const model = await this.tf.load('./max_test_model');
            const result = await this.tf.predict(model, [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]);
            if (!Array.isArray(result) || result.length !== 1) throw new Error('Wrong output shape');
        });

        await this.measure('predict() batch input', async () => {
            const model = await this.tf.load('./max_test_model');
            const inputs = Array.from({ length: 10 }, () =>
                Array.from({ length: 10 }, () => Math.random())
            );
            const result = await this.tf.predict(model, inputs);
            if (result.length !== 10) throw new Error('Wrong batch size');
            this.log.info('Predictions', result.slice(0, 3).map(p => p[0].toFixed(4)).join(', ') + '...');
        });

        await this.measure('predict() validation', async () => {
            try {
                await this.tf.predict(this.trainedModel, []);
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('non-empty')) throw e;
            }
        });
    }

    async testEvaluation() {
        this.log.header('Model Evaluation');

        await this.measure('evaluate()', async () => {
            const model = await this.tf.load('./max_test_model');
            const xTest = Array.from({ length: 50 }, () =>
                Array.from({ length: 10 }, () => Math.random())
            );
            const yTest = Array.from({ length: 50 }, () => [Math.round(Math.random())]);

            const metrics = await this.tf.evaluate(model, xTest, yTest);
            if (typeof metrics.loss !== 'number') throw new Error('No loss');
            this.log.info('Test Loss', metrics.loss.toFixed(4));
        });
    }

    async testCustomCodeExecution() {
        this.log.header('Custom Code Execution');

        await this.measure('run() basic tensor ops', async () => {
            const result = await this.tf.run(async ({ tf }) => {
                const a = tf.tensor([1, 2, 3]);
                const b = tf.tensor([4, 5, 6]);
                const c = a.add(b);
                const data = await c.array();
                a.dispose(); b.dispose(); c.dispose();
                return data;
            });
            if (JSON.stringify(result) !== '[5,7,9]') throw new Error('Wrong result');
        });

        await this.measure('run() matrix operations', async () => {
            const result = await this.tf.run(async ({ tf }) => {
                const a = tf.tensor2d([[1, 2], [3, 4]]);
                const b = tf.tensor2d([[5, 6], [7, 8]]);
                const c = tf.matMul(a, b);
                const data = await c.array();
                a.dispose(); b.dispose(); c.dispose();
                return data;
            });
            if (result[0][0] !== 19) throw new Error('MatMul wrong');
        });

        await this.measure('run() with arguments', async () => {
            const result = await this.tf.run(async (tf, multiplier) => {
                const a = tf.tensor([1, 2, 3]);
                const b = a.mul(multiplier);
                const data = await b.array();
                a.dispose(); b.dispose();
                return data;
            }, 10);
            if (JSON.stringify(result) !== '[10,20,30]') throw new Error('Args not passed');
        });

        await this.measure('run() complex operations', async () => {
            const result = await this.tf.run(async ({ tf }) => {
                const tensor = tf.randomNormal([100, 100]);
                const mean = tensor.mean();
                const std = tf.moments(tensor).variance.sqrt();
                const data = { mean: await mean.array(), std: await std.array() };
                tensor.dispose(); mean.dispose(); std.dispose();
                return Math.abs(data.mean) < 0.5;
            });
            if (!result) throw new Error('Random mean not near 0');
        });
    }

    async testMemoryManagement() {
        this.log.header('Memory Management');

        await this.measure('getInfo() memory stats', async () => {
            const info = await this.tf.getInfo();
            if (typeof info.memory.numTensors !== 'number') throw new Error('No numTensors');
            this.log.info('Tensors', info.memory.numTensors);
        });

        await this.measure('disposeAll()', async () => {
            const before = await this.tf.getInfo();
            await this.tf.disposeAll();
            const after = await this.tf.getInfo();
            this.log.info('Before', before.memory.numTensors + ' tensors');
            this.log.info('After', after.memory.numTensors + ' tensors');
        });
    }

    async testEnvironmentFlags() {
        this.log.header('Environment Flags');

        await this.measure('getInfo() flags', async () => {
            const info = await this.tf.getInfo();
            if (!info.flags || typeof info.flags !== 'object') throw new Error('No flags');
            this.log.info('Flags count', Object.keys(info.flags).length);
        });

        await this.measure('setFlag()', async () => {
            await this.tf.setFlag('DEBUG', false);
        });

        await this.measure('getProfile()', async () => {
            const profile = this.tf.getProfile();
            if (!profile.entries) throw new Error('No entries');
            if (!profile.summary) throw new Error('No summary');
            this.log.info('Profile entries', profile.entries.length);
        });
    }

    async testEdgeCases() {
        this.log.header('Edge Cases');

        await this.measure('Empty normalize input throws', async () => {
            try {
                normalize([]);
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('non-empty')) throw e;
            }
        });

        await this.measure('trainTestSplit length mismatch throws', async () => {
            try {
                trainTestSplit([1, 2, 3], [1, 2]);
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('same length')) throw e;
            }
        });

        await this.measure('accuracy length mismatch throws', async () => {
            try {
                accuracy([1, 2], [1]);
                throw new Error('Should have thrown');
            } catch (e) {
                if (!e.message.includes('same length')) throw e;
            }
        });

        await this.measure('Multiple ready() calls safe', async () => {
            await this.tf.ready();
            await this.tf.ready();
        });
    }

    async testCleanup() {
        this.log.header('Cleanup');

        await this.measure('close()', async () => {
            await this.tf.close();
            if (this.tf.isReady()) throw new Error('Should not be ready');
        });
    }

    printFinalReport() {
        const duration = Date.now() - this.startTime;

        console.log('');
        this.log.divider();
        console.log('');
        console.log(chalk.bold('Test Results:'));
        console.log(chalk.green(`  ✓ Passed:  ${this.passed}`));
        console.log(chalk.red(`  ✗ Failed:  ${this.failed}`));
        console.log(chalk.yellow(`  ⊘ Skipped: ${this.skipped}`));
        console.log(chalk.gray(`  ⏱ Duration: ${formatDuration(duration)}`));
        console.log('');
        this.log.divider();
        console.log('');

        if (this.failed > 0) {
            console.log(chalk.red.bold('❌ Some tests failed!'));
            console.log('');
            console.log(chalk.red('Failed tests:'));
            for (const t of this.testResults.filter(t => t.status === 'failed')) {
                console.log(chalk.red(`  - ${t.name}: ${t.error}`));
            }
            process.exit(1);
        } else {
            console.log(chalk.green.bold('✅ All tests passed! Ready for production.'));
        }
        console.log('');
    }
}

const suite = new MaxTestSuite();
suite.run().catch(err => {
    console.error(chalk.red.bold('Test suite crashed:'), err.message);
    console.error(err.stack);
    process.exit(1);
});
