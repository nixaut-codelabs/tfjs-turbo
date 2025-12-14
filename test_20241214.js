/**
 * tfjs-turbo Final Pre-Release Test
 * Date: 2024-12-14
 * 
 * Tests all critical paths before npm publish.
 * Run: bun test_20241214.js
 */

import {
    TensorFlow,
    BucketManager,
    Logger,
    Profiler,
    createEarlyStopping,
    createLearningRateScheduler,
    createProgressCallback,
    normalize,
    trainTestSplit,
    oneHotEncode,
    accuracy,
    confusionMatrix,
    formatBytes,
    formatDuration,
    VALID_BACKENDS,
    DEFAULT_OPTIONS
} from './src/index.js';

const TESTS = [];
let passed = 0;
let failed = 0;

async function test(name, fn) {
    try {
        await fn();
        console.log(`  ✓ ${name}`);
        passed++;
        TESTS.push({ name, status: 'pass' });
    } catch (e) {
        console.log(`  ✗ ${name}: ${e.message}`);
        failed++;
        TESTS.push({ name, status: 'fail', error: e.message });
    }
}

async function runTests() {
    console.log('\n🔬 tfjs-turbo FINAL PRE-RELEASE TEST\n');
    console.log('='.repeat(60) + '\n');

    // ═══════════════════════════════════════════════════════════
    // SECTION 1: IMPORTS & EXPORTS
    // ═══════════════════════════════════════════════════════════
    console.log('📦 1. Import/Export Verification\n');

    await test('TensorFlow class exists', async () => {
        if (typeof TensorFlow !== 'function') throw new Error('Not a class');
    });

    await test('BucketManager class exists', async () => {
        if (typeof BucketManager !== 'function') throw new Error('Not a class');
    });

    await test('All data utils exported', async () => {
        if (typeof normalize !== 'function') throw new Error('normalize missing');
        if (typeof trainTestSplit !== 'function') throw new Error('trainTestSplit missing');
        if (typeof oneHotEncode !== 'function') throw new Error('oneHotEncode missing');
        if (typeof accuracy !== 'function') throw new Error('accuracy missing');
    });

    await test('Constants exported', async () => {
        if (!Array.isArray(VALID_BACKENDS)) throw new Error('VALID_BACKENDS missing');
        if (typeof DEFAULT_OPTIONS !== 'object') throw new Error('DEFAULT_OPTIONS missing');
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION 2: DATA UTILITIES (No browser needed)
    // ═══════════════════════════════════════════════════════════
    console.log('\n📊 2. Data Utilities\n');

    await test('normalize() minmax', async () => {
        const result = normalize([[0, 10], [5, 5], [10, 0]], { method: 'minmax' });
        if (result[0][0] !== 0 || result[2][0] !== 1) throw new Error('Wrong normalization');
    });

    await test('trainTestSplit() 80/20', async () => {
        const x = Array.from({ length: 100 }, (_, i) => [i]);
        const y = Array.from({ length: 100 }, (_, i) => [i % 2]);
        const { xTrain, xTest } = trainTestSplit(x, y, { testSize: 0.2 });
        if (xTrain.length !== 80 || xTest.length !== 20) throw new Error('Wrong split');
    });

    await test('oneHotEncode()', async () => {
        const encoded = oneHotEncode([0, 1, 2], 3);
        if (encoded[0][0] !== 1 || encoded[1][1] !== 1 || encoded[2][2] !== 1) {
            throw new Error('Wrong encoding');
        }
    });

    await test('accuracy() perfect score', async () => {
        const preds = [[1, 0], [0, 1], [1, 0]];
        const labels = [[1, 0], [0, 1], [1, 0]];
        const acc = accuracy(preds, labels);
        if (acc !== 1) throw new Error(`Expected 1, got ${acc}`);
    });

    await test('confusionMatrix() shape', async () => {
        const preds = [[1, 0], [0, 1]];
        const labels = [[1, 0], [0, 1]];
        const cm = confusionMatrix(preds, labels, 2);
        if (cm.length !== 2 || cm[0].length !== 2) throw new Error('Wrong shape');
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION 3: BUCKET MANAGER
    // ═══════════════════════════════════════════════════════════
    console.log('\n🪣 3. BucketManager\n');

    await test('Text bucket selection', async () => {
        const bm = new BucketManager({ textBuckets: [128, 256, 512] });
        const r1 = bm.selectTextBucket(100);
        if (r1.bucket !== 128) throw new Error(`Wrong bucket: ${r1.bucket}`);
        const r2 = bm.selectTextBucket(200);
        if (r2.bucket !== 256) throw new Error(`Wrong bucket: ${r2.bucket}`);
        const r3 = bm.selectTextBucket(600);
        if (r3.bucket !== 512) throw new Error('Should cap at max');
    });

    await test('Image bucket selection', async () => {
        const bm = new BucketManager({ imageBuckets: [[224, 224], [384, 384]] });
        const result = bm.selectImageBucket(300, 300);
        if (result.bucket[0] !== 384) throw new Error(`Wrong image bucket: ${result.bucket}`);
    });

    await test('LRU cache', async () => {
        const bm = new BucketManager({ maxCachedModels: 2 });
        bm.setInCache('arch1', 128, 'wasm', { id: 1 });
        bm.setInCache('arch2', 256, 'wasm', { id: 2 });
        bm.setInCache('arch3', 512, 'wasm', { id: 3 });
        // First should be evicted
        if (bm.getFromCache('arch1', 128, 'wasm') !== null) throw new Error('Should be evicted');
        if (!bm.getFromCache('arch3', 512, 'wasm')) throw new Error('Should exist');
    });

    await test('padSequence()', async () => {
        const { padded, mask } = BucketManager.padSequence([1, 2, 3], 5);
        if (padded.length !== 5) throw new Error('Wrong length');
        if (mask[3] !== 0) throw new Error('Wrong mask');
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION 4: CALLBACKS & SCHEDULERS
    // ═══════════════════════════════════════════════════════════
    console.log('\n⚡ 4. Callbacks & Schedulers\n');

    await test('createEarlyStopping()', async () => {
        const es = createEarlyStopping({ patience: 3 });
        const state = es.getState();
        if (typeof state.wait !== 'number') throw new Error('Invalid state');
    });

    await test('createLearningRateScheduler()', async () => {
        const scheduler = createLearningRateScheduler({ schedule: 'step', initialLR: 0.1 });
        const lr = scheduler(10);
        if (typeof lr !== 'number' || lr <= 0) throw new Error('Invalid LR');
    });

    await test('createProgressCallback()', async () => {
        let epochCount = 0;
        const cb = createProgressCallback({
            onEpochEnd: () => epochCount++
        });
        if (typeof cb.onEpochEnd !== 'function') throw new Error('Invalid callback');
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION 5: TENSORFLOW CORE (Browser required)
    // ═══════════════════════════════════════════════════════════
    console.log('\n🧠 5. TensorFlow Core\n');

    const tf = new TensorFlow({
        backend: 'wasm',
        verbose: false,
        headless: true,
        simd: true
    });

    await test('ready()', async () => {
        await tf.ready();
        if (!tf.isReady()) throw new Error('Not ready');
    });

    await test('getActualBackend()', async () => {
        const backend = tf.getActualBackend();
        if (backend !== 'wasm') throw new Error(`Expected wasm, got ${backend}`);
    });

    await test('getOptions()', async () => {
        const opts = tf.getOptions();
        if (opts.backend !== 'wasm') throw new Error('Wrong options');
    });

    await test('warmup()', async () => {
        const result = await tf.warmup(2);
        if (typeof result.time !== 'number') throw new Error('Invalid warmup result');
    });

    await test('getInfo()', async () => {
        const info = await tf.getInfo();
        if (!info.backend || !info.version) throw new Error('Invalid info');
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION 6: TRAINING
    // ═══════════════════════════════════════════════════════════
    console.log('\n🏋️ 6. Training\n');

    let trainedModel = null;

    await test('train() basic', async () => {
        const result = await tf.train({
            layers: [
                { type: 'dense', units: 16, activation: 'relu', inputShape: [4] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 100, features: 4, type: 'binary' },
            fit: { epochs: 3, verbose: false }
        });
        if (!result.model || !result.history) throw new Error('Invalid train result');
        trainedModel = result.model;
    });

    await test('analyzeModelComplexity()', async () => {
        const analysis = tf.analyzeModelComplexity({
            layers: [
                { type: 'dense', units: 128, inputShape: [64] },
                { type: 'dense', units: 1 }
            ],
            data: { features: 64, samples: 1000 },
            fit: { epochs: 10 }
        });
        if (typeof analysis.estimatedParams !== 'number') throw new Error('Invalid analysis');
        if (!analysis.recommendation) throw new Error('No recommendation');
    });

    await test('train() with callbacks', async () => {
        let epochFired = false;
        await tf.train({
            layers: [
                { type: 'dense', units: 8, activation: 'relu', inputShape: [2] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 50, features: 2, type: 'binary' },
            fit: { epochs: 2, verbose: false },
            callbacks: {
                onEpochEnd: () => { epochFired = true; }
            }
        });
        if (!epochFired) throw new Error('Callback not fired');
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION 7: MODEL OPERATIONS
    // ═══════════════════════════════════════════════════════════
    console.log('\n💾 7. Model Operations\n');

    await test('save()', async () => {
        const result = tf.save(trainedModel, './test_final_model');
        if (!result.modelPath || !result.weightsPath) throw new Error('Save failed');
    });

    await test('load()', async () => {
        const loaded = tf.load('./test_final_model');
        if (!loaded.topology || !loaded.weightData) throw new Error('Load failed');
    });

    await test('summary()', async () => {
        const summary = await tf.summary(trainedModel);
        if (typeof summary.totalParams !== 'number') throw new Error('Invalid summary');
    });

    await test('predict()', async () => {
        const predictions = await tf.predict(trainedModel, [[1, 2, 3, 4], [0.5, 0.5, 0.5, 0.5]]);
        if (predictions.length !== 2) throw new Error('Wrong prediction count');
    });

    await test('predictStream()', async () => {
        const inputs = Array.from({ length: 10 }, () => [1, 2, 3, 4]);
        let batchCount = 0;
        for await (const batch of tf.predictStream(trainedModel, inputs, { batchSize: 3 })) {
            batchCount++;
            if (batch.progress > 1 || batch.progress < 0) throw new Error('Invalid progress');
        }
        if (batchCount !== 4) throw new Error(`Expected 4 batches, got ${batchCount}`);
    });

    await test('evaluate()', async () => {
        const xTest = Array.from({ length: 20 }, () => [1, 2, 3, 4]);
        const yTest = Array.from({ length: 20 }, () => [1]);
        const metrics = await tf.evaluate(trainedModel, xTest, yTest);
        if (typeof metrics.loss !== 'number') throw new Error('No loss metric');
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION 8: MEMORY MANAGEMENT
    // ═══════════════════════════════════════════════════════════
    console.log('\n🧹 8. Memory Management\n');

    await test('trackMemory()', async () => {
        const entry = await tf.trackMemory('test1');
        if (entry === null || typeof entry.numTensors !== 'number') {
            throw new Error('Invalid memory entry');
        }
    });

    await test('getMemoryReport()', async () => {
        await tf.trackMemory('test2');
        const report = tf.getMemoryReport();
        if (!report.entries || report.entries.length < 2) throw new Error('Invalid report');
    });

    await test('checkMemoryLeak()', async () => {
        const result = await tf.checkMemoryLeak();
        if (typeof result.checked !== 'boolean') throw new Error('Invalid leak check');
    });

    await test('clearMemoryLog()', async () => {
        tf.clearMemoryLog();
        const report = tf.getMemoryReport();
        if (report.entries.length !== 0) throw new Error('Log not cleared');
    });

    await test('tidy()', async () => {
        const result = await tf.tidy(async (tfInner) => {
            return 42;
        });
        if (result !== 42) throw new Error('Tidy returned wrong value');
    });

    await test('disposeAll()', async () => {
        await tf.disposeAll();
        const info = await tf.getInfo();
        // After dispose, tensors should be minimal
        if (info.memory.numTensors > 10) throw new Error('Too many tensors after dispose');
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION 9: UTILITIES
    // ═══════════════════════════════════════════════════════════
    console.log('\n🔧 9. Utilities\n');

    await test('run() custom code', async () => {
        const result = await tf.run(async (tfInner) => {
            const a = tfInner.tensor([1, 2, 3]);
            const sum = tfInner.sum(a).dataSync()[0];
            a.dispose();
            return sum;
        });
        if (result !== 6) throw new Error(`Expected 6, got ${result}`);
    });

    await test('setFlag()', async () => {
        await tf.setFlag('DEBUG', false);
        // No error = pass
    });

    await test('getProfile()', async () => {
        const profile = tf.getProfile();
        if (!profile.entries || !profile.summary) throw new Error('Invalid profile');
    });

    await test('formatBytes()', async () => {
        const result = formatBytes(1024 * 1024);
        if (!result.includes('MB') && !result.includes('1')) throw new Error('Wrong format');
    });

    await test('formatDuration()', async () => {
        const result = formatDuration(5000);
        if (!result.includes('s')) throw new Error('Wrong format');
    });

    await test('TensorFlow.getSystemInfo()', async () => {
        const info = TensorFlow.getSystemInfo();
        if (!info.runtime || !info.cpus) throw new Error('Invalid system info');
    });

    // ═══════════════════════════════════════════════════════════
    // CLEANUP
    // ═══════════════════════════════════════════════════════════
    console.log('\n🧹 10. Cleanup\n');

    await test('close()', async () => {
        await tf.close();
        if (tf.isReady()) throw new Error('Should not be ready after close');
    });

    // Cleanup test model
    const fs = await import('fs');
    try { fs.rmSync('./test_final_model', { recursive: true }); } catch { }

    // ═══════════════════════════════════════════════════════════
    // SUMMARY
    // ═══════════════════════════════════════════════════════════
    console.log('\n' + '='.repeat(60));
    console.log('\n📊 FINAL TEST SUMMARY\n');
    console.log(`  ✓ Passed: ${passed}`);
    console.log(`  ✗ Failed: ${failed}`);
    console.log(`  Total: ${TESTS.length}`);

    if (failed === 0) {
        console.log('\n  ╔═════════════════════════════════════════════════════════╗');
        console.log('  ║  ✅ ALL TESTS PASSED - READY FOR PUBLISH!              ║');
        console.log('  ╚═════════════════════════════════════════════════════════╝\n');
    } else {
        console.log('\n  ╔═════════════════════════════════════════════════════════╗');
        console.log('  ║  ❌ SOME TESTS FAILED - FIX BEFORE PUBLISH!            ║');
        console.log('  ╚═════════════════════════════════════════════════════════╝\n');
        console.log('  Failed tests:');
        TESTS.filter(t => t.status === 'fail').forEach(t => {
            console.log(`    - ${t.name}: ${t.error}`);
        });
    }

    return failed === 0;
}

runTests()
    .then(success => process.exit(success ? 0 : 1))
    .catch(err => {
        console.error('❌ Test runner crashed:', err);
        process.exit(1);
    });
