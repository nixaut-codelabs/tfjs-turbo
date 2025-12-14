/**
 * ╔═══════════════════════════════════════════════════════════════════════════╗
 * ║                         tfjs-turbo ULTRA TEST                              ║
 * ║                   Comprehensive Test Suite for Friends                     ║
 * ╚═══════════════════════════════════════════════════════════════════════════╝
 * 
 * Run with: node ultra-test.js  OR  bun ultra-test.js
 * 
 * This tests EVERYTHING without destroying your CPU/GPU.
 * Expected time: ~60-90 seconds
 */

import chalk from 'chalk';

console.log('\n');
console.log(chalk.bgMagenta.white.bold('  ╔═══════════════════════════════════════════════════════════════╗  '));
console.log(chalk.bgMagenta.white.bold('  ║           tfjs-turbo ULTRA TEST v2.0.0-beta.1                 ║  '));
console.log(chalk.bgMagenta.white.bold('  ║         Complete Test Suite - All Features                    ║  '));
console.log(chalk.bgMagenta.white.bold('  ╚═══════════════════════════════════════════════════════════════╝  '));
console.log('\n');

import {
    TensorFlow,
    BucketManager,
    Logger,
    Profiler,
    getSystemInfo,
    formatBytes,
    formatDuration,
    normalize,
    trainTestSplit,
    oneHotEncode,
    shuffleArray,
    batchGenerator,
    accuracy,
    confusionMatrix,
    classificationReport,
    createEarlyStopping,
    createLearningRateScheduler,
    VALID_BACKENDS,
    DEFAULT_OPTIONS
} from './src/index.js';

const sysInfo = getSystemInfo();
console.log(chalk.cyan('System Info:'));
console.log(chalk.gray(`  Runtime: ${sysInfo.runtime} ${sysInfo.version}`));
console.log(chalk.gray(`  Platform: ${sysInfo.platform} (${sysInfo.arch})`));
console.log(chalk.gray(`  CPU: ${sysInfo.cpuModel}`));
console.log(chalk.gray(`  Cores: ${sysInfo.cpus}`));
console.log(chalk.gray(`  Memory: ${(sysInfo.memory / 1024).toFixed(1)} GB`));
console.log('');

const startTime = Date.now();
let totalPassed = 0;
let totalFailed = 0;
let totalSkipped = 0;

const sections = [];

async function section(name, tests) {
    console.log(chalk.cyan.bold(`\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━`));
    console.log(chalk.cyan.bold(`  ${name}`));
    console.log(chalk.cyan.bold(`━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n`));

    let passed = 0;
    let failed = 0;
    let skipped = 0;

    for (const { name: testName, fn, skip } of tests) {
        if (skip) {
            console.log(chalk.yellow('  ⊘'), chalk.gray(testName), chalk.yellow('(skipped)'));
            skipped++;
            continue;
        }

        try {
            const start = performance.now();
            await fn();
            const duration = performance.now() - start;
            console.log(chalk.green('  ✓'), testName, chalk.gray(`(${duration.toFixed(0)}ms)`));
            passed++;
        } catch (e) {
            console.log(chalk.red('  ✗'), testName);
            console.log(chalk.red(`      Error: ${e.message}`));
            failed++;
        }
    }

    sections.push({ name, passed, failed, skipped });
    totalPassed += passed;
    totalFailed += failed;
    totalSkipped += skipped;
}

async function runAllTests() {
    // ═══════════════════════════════════════════════════════════════
    // SECTION 1: Imports & Constants
    // ═══════════════════════════════════════════════════════════════
    await section('1️⃣  Imports & Constants', [
        { name: 'TensorFlow class exists', fn: () => { if (!TensorFlow) throw new Error(); } },
        { name: 'BucketManager class exists', fn: () => { if (!BucketManager) throw new Error(); } },
        { name: 'Logger class exists', fn: () => { if (!Logger) throw new Error(); } },
        { name: 'Profiler class exists', fn: () => { if (!Profiler) throw new Error(); } },
        { name: 'getSystemInfo works', fn: () => { if (!getSystemInfo()) throw new Error(); } },
        { name: 'VALID_BACKENDS includes wasm', fn: () => { if (!VALID_BACKENDS.includes('wasm')) throw new Error(); } },
        { name: 'DEFAULT_OPTIONS has backend', fn: () => { if (!DEFAULT_OPTIONS.backend) throw new Error(); } },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 2: Data Utilities
    // ═══════════════════════════════════════════════════════════════
    await section('2️⃣  Data Utilities', [
        {
            name: 'normalize() min-max', fn: () => {
                const result = normalize([[0, 10], [5, 5]], { method: 'minmax' });
                if (result[0][0] !== 0 || result[0][1] !== 1) throw new Error();
            }
        },
        {
            name: 'normalize() z-score', fn: () => {
                const result = normalize([[1, 2, 3], [4, 5, 6]], { method: 'zscore' });
                if (!Array.isArray(result)) throw new Error();
            }
        },
        {
            name: 'trainTestSplit() 80/20', fn: () => {
                const { xTrain, xTest } = trainTestSplit([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], { testSize: 0.2 });
                if (xTrain.length !== 8 || xTest.length !== 2) throw new Error();
            }
        },
        {
            name: 'oneHotEncode()', fn: () => {
                const encoded = oneHotEncode([0, 1, 2], 3);
                if (encoded[0][0] !== 1 || encoded[1][1] !== 1 || encoded[2][2] !== 1) throw new Error();
            }
        },
        {
            name: 'shuffleArray()', fn: () => {
                const arr = [1, 2, 3, 4, 5];
                const shuffled = shuffleArray([...arr], 42);
                if (shuffled.length !== 5) throw new Error();
            }
        },
        {
            name: 'batchGenerator()', fn: () => {
                const gen = batchGenerator([1, 2, 3, 4], [5, 6, 7, 8], 2);
                let count = 0;
                for (const batch of gen) count++;
                if (count !== 2) throw new Error();
            }
        },
        {
            name: 'accuracy()', fn: () => {
                const acc = accuracy([[0.9, 0.1], [0.1, 0.9]], [[1, 0], [0, 1]]);
                if (acc !== 1) throw new Error();
            }
        },
        {
            name: 'confusionMatrix()', fn: () => {
                const cm = confusionMatrix([[1, 0], [0, 1], [1, 0]], [[1, 0], [0, 1], [0, 1]], 2);
                if (cm.length !== 2) throw new Error();
            }
        },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 3: Callbacks & Schedulers
    // ═══════════════════════════════════════════════════════════════
    await section('3️⃣  Callbacks & Schedulers', [
        {
            name: 'createEarlyStopping()', fn: () => {
                const es = createEarlyStopping({ patience: 3 });
                es.onEpochEnd(0, { val_loss: 0.5 });
                if (!es.getState()) throw new Error();
            }
        },
        {
            name: 'EarlyStopping triggers stop', fn: () => {
                const es = createEarlyStopping({ patience: 2, monitor: 'loss' });
                es.onEpochEnd(0, { loss: 0.5 });
                es.onEpochEnd(1, { loss: 0.6 });
                const result = es.onEpochEnd(2, { loss: 0.7 });
                if (!result.stop) throw new Error();
            }
        },
        {
            name: 'createLearningRateScheduler() step', fn: () => {
                const lr = createLearningRateScheduler({ schedule: 'step', initialLR: 0.01 });
                if (typeof lr(5) !== 'number') throw new Error();
            }
        },
        {
            name: 'LearningRateScheduler exponential', fn: () => {
                const lr = createLearningRateScheduler({ schedule: 'exponential', initialLR: 0.01 });
                if (lr(10) >= 0.01) throw new Error();
            }
        },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 4: BucketManager
    // ═══════════════════════════════════════════════════════════════
    await section('4️⃣  BucketManager', [
        {
            name: 'Text bucket: 100 → 256', fn: () => {
                const bm = new BucketManager();
                const r = bm.selectTextBucket(100);
                if (r.bucket !== 256) throw new Error();
            }
        },
        {
            name: 'Text bucket: 1000 → 1024', fn: () => {
                const bm = new BucketManager();
                const r = bm.selectTextBucket(1000);
                if (r.bucket !== 1024) throw new Error();
            }
        },
        {
            name: 'Image bucket: 200x200 → 224x224', fn: () => {
                const bm = new BucketManager();
                const r = bm.selectImageBucket(200, 200);
                if (r.bucket[0] !== 224) throw new Error();
            }
        },
        {
            name: 'Audio bucket: 20000 → 32000', fn: () => {
                const bm = new BucketManager();
                const r = bm.selectAudioBucket(20000);
                if (r.bucket !== 32000) throw new Error();
            }
        },
        {
            name: 'LRU Cache set/get', fn: () => {
                const bm = new BucketManager({ maxCachedModels: 2 });
                bm.setInCache('a', 256, 'wasm', { x: 1 });
                if (!bm.getFromCache('a', 256, 'wasm')) throw new Error();
            }
        },
        {
            name: 'LRU Cache eviction', fn: () => {
                const bm = new BucketManager({ maxCachedModels: 2 });
                bm.setInCache('a', 256, 'wasm', {});
                bm.setInCache('b', 512, 'wasm', {});
                bm.setInCache('c', 1024, 'wasm', {});
                if (bm.getFromCache('a', 256, 'wasm')) throw new Error('a should be evicted');
            }
        },
        {
            name: 'padSequence()', fn: () => {
                const { padded, mask } = BucketManager.padSequence([1, 2], 5);
                if (padded.length !== 5 || mask[2] !== 0) throw new Error();
            }
        },
        {
            name: 'getResizeDimensions() letterbox', fn: () => {
                const r = BucketManager.getResizeDimensions(480, 640, [224, 224], 'letterbox');
                if (r.padTop === undefined) throw new Error();
            }
        },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 5: TensorFlow Initialization
    // ═══════════════════════════════════════════════════════════════
    console.log(chalk.yellow('\n⏳ Starting browser... (this may take a few seconds)\n'));

    const tf = new TensorFlow({
        backend: 'wasm',
        verbose: true,
        protocolTimeout: 0,
        profileDir: './.ultra-test-profile',
        memoryLeakThreshold: 100
    });

    await section('5️⃣  TensorFlow Initialization', [
        {
            name: 'TensorFlow.ready()', fn: async () => {
                await tf.ready();
                if (!tf.isReady()) throw new Error();
            }
        },
        {
            name: 'getOptions() returns config', fn: () => {
                const opts = tf.getOptions();
                if (opts.backend !== 'wasm') throw new Error();
            }
        },
        {
            name: 'getActualBackend()', fn: () => {
                if (tf.getActualBackend() !== 'wasm') throw new Error();
            }
        },
        {
            name: 'warmup() runs', fn: async () => {
                const r = await tf.warmup(2);
                if (r.time <= 0) throw new Error();
            }
        },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 6: Training & Callbacks
    // ═══════════════════════════════════════════════════════════════
    let trainedModel = null;
    let callbacksFired = { begin: false, end: false, epoch: false };

    await section('6️⃣  Training & Callbacks', [
        {
            name: 'train() with callbacks', fn: async () => {
                const result = await tf.train({
                    layers: [
                        { type: 'dense', units: 16, activation: 'relu', inputShape: [5] },
                        { type: 'dense', units: 1, activation: 'sigmoid' }
                    ],
                    compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
                    data: { samples: 100, features: 5, type: 'binary' },
                    fit: { epochs: 3, batchSize: 32, verbose: false },
                    callbacks: {
                        onTrainBegin: () => { callbacksFired.begin = true; },
                        onTrainEnd: () => { callbacksFired.end = true; },
                        onEpochEnd: () => { callbacksFired.epoch = true; }
                    }
                });
                trainedModel = result.model;
                if (!result.history.loss) throw new Error();
            }
        },
        {
            name: 'onTrainBegin callback fired', fn: () => {
                if (!callbacksFired.begin) throw new Error();
            }
        },
        {
            name: 'onTrainEnd callback fired', fn: () => {
                if (!callbacksFired.end) throw new Error();
            }
        },
        {
            name: 'onEpochEnd callback fired', fn: () => {
                if (!callbacksFired.epoch) throw new Error();
            }
        },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 7: Checkpoint & Resume
    // ═══════════════════════════════════════════════════════════════
    await section('7️⃣  Checkpoint & Resume', [
        {
            name: 'train() with checkpoint enabled', fn: async () => {
                const result = await tf.train({
                    layers: [
                        { type: 'dense', units: 8, activation: 'relu', inputShape: [4] },
                        { type: 'dense', units: 1, activation: 'sigmoid' }
                    ],
                    compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
                    data: { samples: 50, features: 4, type: 'binary' },
                    fit: { epochs: 3, verbose: false },
                    checkpoint: {
                        enabled: true,
                        everyNEpoch: 1,
                        key: 'ultra-test-ckpt'
                    }
                });
                if (result.finalEpoch !== 3) throw new Error();
            }
        },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 8: Model Operations
    // ═══════════════════════════════════════════════════════════════
    await section('8️⃣  Model Operations', [
        {
            name: 'save() model to disk', fn: () => {
                tf.save(trainedModel, './ultra-test-model');
            }
        },
        {
            name: 'load() model from disk', fn: async () => {
                const loaded = await tf.load('./ultra-test-model');
                if (!loaded.topology) throw new Error();
            }
        },
        {
            name: 'summary() returns info', fn: async () => {
                const summary = await tf.summary(trainedModel);
                if (summary.totalParams <= 0) throw new Error();
            }
        },
        {
            name: 'predict() returns results', fn: async () => {
                const preds = await tf.predict(trainedModel, [[1, 2, 3, 4, 5], [0.5, 0.5, 0.5, 0.5, 0.5]]);
                if (preds.length !== 2) throw new Error();
            }
        },
        {
            name: 'evaluate() returns metrics', fn: async () => {
                const xTest = Array.from({ length: 20 }, () => [1, 2, 3, 4, 5]);
                const yTest = Array.from({ length: 20 }, () => [1]);
                const metrics = await tf.evaluate(trainedModel, xTest, yTest);
                if (typeof metrics.loss !== 'number') throw new Error();
            }
        },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 9: Streaming & Advanced
    // ═══════════════════════════════════════════════════════════════
    await section('9️⃣  Streaming & Advanced', [
        {
            name: 'predictStream() yields batches', fn: async () => {
                const inputs = Array.from({ length: 50 }, () => [1, 2, 3, 4, 5]);
                let count = 0;
                for await (const batch of tf.predictStream(trainedModel, inputs, { batchSize: 20 })) {
                    count++;
                }
                if (count !== 3) throw new Error(`Expected 3 batches, got ${count}`);
            }
        },
        {
            name: 'run() custom code', fn: async () => {
                const result = await tf.run(async ({ tf }) => {
                    const a = tf.tensor([1, 2, 3]);
                    const data = await a.array();
                    a.dispose();
                    return data;
                });
                if (result.length !== 3) throw new Error();
            }
        },
        {
            name: 'tidy() memory management', fn: async () => {
                const result = await tf.tidy(({ tf }) => {
                    return tf.scalar(42).dataSync()[0];
                });
                if (result !== 42) throw new Error();
            }
        },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 10: Memory & Info
    // ═══════════════════════════════════════════════════════════════
    await section('🔟  Memory & Info', [
        {
            name: 'getInfo() extended', fn: async () => {
                const info = await tf.getInfo();
                if (!info.backend || info.uptime === undefined) throw new Error();
            }
        },
        {
            name: 'trackMemory()', fn: async () => {
                const entry = await tf.trackMemory('test');
                if (entry.numTensors === undefined) throw new Error();
            }
        },
        {
            name: 'getMemoryReport()', fn: () => {
                const report = tf.getMemoryReport();
                if (!report.entries) throw new Error();
            }
        },
        {
            name: 'checkMemoryLeak()', fn: async () => {
                const result = await tf.checkMemoryLeak();
                if (result.checked === undefined) throw new Error();
            }
        },
        {
            name: 'getProfile()', fn: () => {
                const profile = tf.getProfile();
                if (!profile.entries) throw new Error();
            }
        },
        {
            name: 'setFlag()', fn: async () => {
                await tf.setFlag('DEBUG', false);
            }
        },
    ]);

    // ═══════════════════════════════════════════════════════════════
    // SECTION 11: Cleanup
    // ═══════════════════════════════════════════════════════════════
    await section('1️⃣1️⃣  Cleanup', [
        {
            name: 'disposeAll()', fn: async () => {
                await tf.disposeAll();
            }
        },
        {
            name: 'clearMemoryLog()', fn: () => {
                tf.clearMemoryLog();
            }
        },
        {
            name: 'close()', fn: async () => {
                await tf.close();
                if (tf.isReady()) throw new Error();
            }
        },
    ]);

    // Cleanup test files
    try {
        const { rmSync } = await import('fs');
        rmSync('./ultra-test-model', { recursive: true, force: true });
        rmSync('./.ultra-test-profile', { recursive: true, force: true });
    } catch { }
}

// ═══════════════════════════════════════════════════════════════
// RUN & PRINT RESULTS
// ═══════════════════════════════════════════════════════════════
runAllTests()
    .then(() => {
        const totalTime = Date.now() - startTime;

        console.log('\n');
        console.log(chalk.bgCyan.black.bold('  ╔═══════════════════════════════════════════════════════════════╗  '));
        console.log(chalk.bgCyan.black.bold('  ║                      TEST RESULTS                             ║  '));
        console.log(chalk.bgCyan.black.bold('  ╚═══════════════════════════════════════════════════════════════╝  '));
        console.log('');

        console.log(chalk.bold('  Section Summary:\n'));
        for (const s of sections) {
            const status = s.failed > 0 ? chalk.red('✗') : chalk.green('✓');
            console.log(`  ${status} ${s.name}: ${chalk.green(s.passed + ' passed')}${s.failed > 0 ? ', ' + chalk.red(s.failed + ' failed') : ''}${s.skipped > 0 ? ', ' + chalk.yellow(s.skipped + ' skipped') : ''}`);
        }

        console.log('\n' + chalk.gray('─'.repeat(65)) + '\n');

        console.log(chalk.bold('  Final Results:\n'));
        console.log(`    ✓ Passed:  ${chalk.green.bold(totalPassed)}`);
        console.log(`    ✗ Failed:  ${chalk.red.bold(totalFailed)}`);
        console.log(`    ⊘ Skipped: ${chalk.yellow.bold(totalSkipped)}`);
        console.log(`    ⏱ Time:    ${chalk.cyan.bold(formatDuration(totalTime))}`);
        console.log('');

        if (totalFailed > 0) {
            console.log(chalk.bgRed.white.bold('  ╔═══════════════════════════════════════════════════════════════╗  '));
            console.log(chalk.bgRed.white.bold('  ║                    ❌ SOME TESTS FAILED                        ║  '));
            console.log(chalk.bgRed.white.bold('  ╚═══════════════════════════════════════════════════════════════╝  '));
            process.exit(1);
        } else {
            console.log(chalk.bgGreen.black.bold('  ╔═══════════════════════════════════════════════════════════════╗  '));
            console.log(chalk.bgGreen.black.bold('  ║              ✅ ALL TESTS PASSED! GREAT SUCCESS!              ║  '));
            console.log(chalk.bgGreen.black.bold('  ╚═══════════════════════════════════════════════════════════════╝  '));
            console.log('');
            console.log(chalk.gray('  tfjs-turbo is working correctly on this machine.'));
            console.log(chalk.gray('  Share your results with the developer!\n'));
        }
    })
    .catch(err => {
        console.error(chalk.red.bold('\n❌ Ultra Test crashed:'), err.message);
        console.error(err.stack);
        process.exit(1);
    });
