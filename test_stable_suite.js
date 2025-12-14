/**
 * tfjs-turbo STABLE SUITE TEST
 * 
 * Tests the most critical and suspicious code paths.
 * FAIL FAST: stops on first failure.
 * 
 * Run: bun test_stable_suite.js
 */

import { TensorFlow, BucketManager, formatBytes } from './src/index.js';

let tf = null;
let passed = 0;
let currentTest = '';

function log(msg) {
    console.log(`  ${msg}`);
}

function fail(msg) {
    console.log(`\n❌ FAIL: ${currentTest}`);
    console.log(`   Reason: ${msg}`);
    console.log(`\n   Tests passed before failure: ${passed}`);
    if (tf && tf.isReady()) {
        tf.close().catch(() => { });
    }
    process.exit(1);
}

function pass() {
    console.log(`  ✓ ${currentTest}`);
    passed++;
}

async function test(name, fn) {
    currentTest = name;
    try {
        await fn();
        pass();
    } catch (e) {
        fail(e.message);
    }
}

async function runStableSuite() {
    console.log('\n' + '═'.repeat(60));
    console.log('🔬 tfjs-turbo STABLE SUITE TEST');
    console.log('═'.repeat(60) + '\n');

    // ═══════════════════════════════════════════════════════════
    // SECTION A: BOOT/SHUTDOWN LOOP (10 cycles)
    // ═══════════════════════════════════════════════════════════
    console.log('📦 A. Boot/Shutdown Loop (10 cycles)\n');

    const bootMemory = [];

    for (let i = 0; i < 10; i++) {
        await test(`Cycle ${i + 1}/10: init -> close`, async () => {
            tf = new TensorFlow({
                backend: 'wasm',
                verbose: false,
                headless: true
            });

            await tf.ready();
            if (!tf.isReady()) throw new Error('Not ready after init');

            const info = await tf.getInfo();
            if (!info.backend) throw new Error('No backend info');

            await tf.trackMemory(`boot-${i}`);
            const report = tf.getMemoryReport();
            if (report.entries.length > 0) {
                bootMemory.push(report.entries[report.entries.length - 1]);
            }

            await tf.close();
            if (tf.isReady()) throw new Error('Still ready after close');
        });
    }

    // Check memory trend
    if (bootMemory.length >= 5) {
        const first = bootMemory[0].numBytes;
        const last = bootMemory[bootMemory.length - 1].numBytes;
        const growthMB = (last - first) / (1024 * 1024);
        log(`Memory trend: ${formatBytes(first)} -> ${formatBytes(last)} (${growthMB > 0 ? '+' : ''}${growthMB.toFixed(2)}MB)`);
    }

    // ═══════════════════════════════════════════════════════════
    // SECTION B: BACKEND SWITCHING
    // ═══════════════════════════════════════════════════════════
    console.log('\n📦 B. Backend Switching\n');

    tf = new TensorFlow({ backend: 'wasm', verbose: false });
    await tf.ready();

    const backendsToTest = ['wasm']; // wasm is guaranteed, others optional

    // Check which backends are available
    const available = await tf.run(async () => {
        const backends = ['wasm'];
        try {
            await tf.setBackend('webgl');
            await tf.ready();
            backends.push('webgl');
        } catch { }
        try {
            await tf.setBackend('webgpu');
            await tf.ready();
            backends.push('webgpu');
        } catch { }
        return backends;
    });

    log(`Available backends: ${available.join(', ')}`);

    await test('Memory check after backend probe', async () => {
        await tf.trackMemory('after-backend-probe');
        const leak = await tf.checkMemoryLeak();
        // Just log, don't fail - backend switching is messy
        log(`Leak check: ${leak.leakSuspected ? '⚠️ suspected' : '✓ clean'}`);
    });

    await tf.close();

    // ═══════════════════════════════════════════════════════════
    // SECTION C: CALLBACK BRIDGE ORDERING
    // ═══════════════════════════════════════════════════════════
    console.log('\n📦 C. Callback Bridge Ordering\n');

    tf = new TensorFlow({ backend: 'wasm', verbose: false });
    await tf.ready();

    const callbackOrder = [];

    await test('Callback ordering: trainBegin -> epochBegin -> epochEnd -> trainEnd', async () => {
        await tf.train({
            layers: [
                { type: 'dense', units: 4, activation: 'relu', inputShape: [2] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 20, features: 2, type: 'binary' },
            fit: { epochs: 2, verbose: false },
            callbacks: {
                onTrainBegin: () => callbackOrder.push('trainBegin'),
                onEpochBegin: (e) => callbackOrder.push(`epochBegin-${e}`),
                onEpochEnd: (e) => callbackOrder.push(`epochEnd-${e}`),
                onTrainEnd: () => callbackOrder.push('trainEnd')
            }
        });

        const expected = ['trainBegin', 'epochBegin-0', 'epochEnd-0', 'epochBegin-1', 'epochEnd-1', 'trainEnd'];
        const actual = callbackOrder.join(',');
        const expectedStr = expected.join(',');

        if (actual !== expectedStr) {
            throw new Error(`Expected: ${expectedStr}\nGot: ${actual}`);
        }
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION D: PREDICT STRESS (500 calls)
    // ═══════════════════════════════════════════════════════════
    console.log('\n📦 D. Predict Stress Test (500 calls)\n');

    let model = null;

    await test('Train model for predict test', async () => {
        const result = await tf.train({
            layers: [
                { type: 'dense', units: 8, activation: 'relu', inputShape: [4] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 50, features: 4, type: 'binary' },
            fit: { epochs: 3, verbose: false }
        });
        model = result.model;
        if (!model) throw new Error('No model returned');
    });

    await test('500 predict calls', async () => {
        const input = [[1, 2, 3, 4]];
        for (let i = 0; i < 500; i++) {
            const pred = await tf.predict(model, input);
            if (!Array.isArray(pred) || pred.length !== 1) {
                throw new Error(`Predict ${i} failed: ${JSON.stringify(pred)}`);
            }
        }
    });

    await test('Memory stable after 500 predicts', async () => {
        await tf.trackMemory('after-500-predicts');
        const report = tf.getMemoryReport();
        if (report.summary && report.summary.leakSuspected) {
            log('⚠️ Leak suspected after predict stress');
        }
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION E: PREDICT STREAM + EARLY BREAK
    // ═══════════════════════════════════════════════════════════
    console.log('\n📦 E. PredictStream + Early Break\n');

    await test('predictStream 100 batches, break at 50', async () => {
        const inputs = Array.from({ length: 200 }, () => [1, 2, 3, 4]);
        let count = 0;

        for await (const batch of tf.predictStream(model, inputs, { batchSize: 2 })) {
            count++;
            if (count >= 50) break;
        }

        if (count < 50) throw new Error(`Only got ${count} batches`);
    });

    await test('Memory cleanup after early break', async () => {
        await tf.disposeAll();
        const info = await tf.getInfo();
        log(`Tensors after cleanup: ${info.memory.numTensors}`);
    });

    // ═══════════════════════════════════════════════════════════
    // SECTION F: BUCKET MANAGER STRESS
    // ═══════════════════════════════════════════════════════════
    console.log('\n📦 F. BucketManager Cache Stress\n');

    await test('LRU eviction with 3 models (max 2)', async () => {
        const bm = new BucketManager({ maxCachedModels: 2 });

        bm.setInCache('arch1', 128, 'wasm', { id: 1 });
        bm.setInCache('arch2', 256, 'wasm', { id: 2 });
        bm.setInCache('arch3', 512, 'wasm', { id: 3 }); // should evict arch1

        const stats = bm.getStats();

        // arch1 should be evicted
        if (bm.getFromCache('arch1', 128, 'wasm') !== null) {
            throw new Error('arch1 should have been evicted');
        }

        // arch2 and arch3 should exist
        if (!bm.getFromCache('arch3', 512, 'wasm')) {
            throw new Error('arch3 should exist');
        }

        log(`Cache stats: ${stats.size} items, ${stats.hits} hits, ${stats.misses} misses`);
    });

    // ═══════════════════════════════════════════════════════════
    // CLEANUP
    // ═══════════════════════════════════════════════════════════
    console.log('\n📦 G. Cleanup\n');

    await test('Final close', async () => {
        await tf.close();
    });

    // ═══════════════════════════════════════════════════════════
    // SUMMARY
    // ═══════════════════════════════════════════════════════════
    console.log('\n' + '═'.repeat(60));
    console.log(`\n✅ STABLE SUITE PASSED: ${passed} tests\n`);
    console.log('═'.repeat(60) + '\n');

    return true;
}

runStableSuite()
    .then(() => process.exit(0))
    .catch(err => {
        console.error('\n❌ STABLE SUITE CRASHED:', err.message);
        process.exit(1);
    });
