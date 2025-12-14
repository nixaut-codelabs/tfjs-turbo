import chalk from 'chalk';
import { TensorFlow, getSystemInfo, formatDuration } from './src/index.js';

console.log(chalk.bgGreen.black.bold('\n tfjs-turbo v2.0 New Features Test \n'));

const sysInfo = getSystemInfo();
console.log(chalk.gray('  Runtime:'), sysInfo.runtime, sysInfo.version);
console.log(chalk.gray('  CPU:'), sysInfo.cpuModel);
console.log('');

async function testNewFeatures() {
    let passed = 0;
    let failed = 0;

    const test = async (name, fn) => {
        try {
            const start = performance.now();
            await fn();
            console.log(chalk.green('  ✓'), name, chalk.gray(`(${(performance.now() - start).toFixed(1)}ms)`));
            passed++;
        } catch (e) {
            console.log(chalk.red('  ✗'), name + ':', e.message);
            failed++;
        }
    };

    // === P0.1: protocolTimeout & profileDir ===
    console.log(chalk.cyan.bold('\n━━━ P0.1: Puppeteer Stability Options ━━━\n'));

    await test('protocolTimeout option accepted', async () => {
        const tf = new TensorFlow({
            backend: 'wasm',
            protocolTimeout: 0,
            verbose: false
        });
        const opts = tf.getOptions();
        if (opts.protocolTimeout !== 0) throw new Error('protocolTimeout not set');
    });

    await test('profileDir option accepted', async () => {
        const tf = new TensorFlow({
            backend: 'wasm',
            profileDir: './.tfjs-turbo-profile',
            verbose: false
        });
        const opts = tf.getOptions();
        if (opts.profileDir !== './.tfjs-turbo-profile') throw new Error('profileDir not set');
    });

    // === P0.2: Callback Bridge ===
    console.log(chalk.cyan.bold('\n━━━ P0.2: Callback Bridge ━━━\n'));

    const tf = new TensorFlow({
        backend: 'wasm',
        verbose: true,
        protocolTimeout: 0
    });
    await tf.ready();

    await test('Callback bridge receives events', async () => {
        let epochBeginCalled = false;
        let epochEndCalled = false;
        let trainBeginCalled = false;
        let trainEndCalled = false;

        await tf.train({
            layers: [
                { type: 'dense', units: 8, activation: 'relu', inputShape: [4] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 50, features: 4, type: 'binary' },
            fit: { epochs: 2, verbose: false },
            callbacks: {
                onEpochBegin: () => { epochBeginCalled = true; },
                onEpochEnd: () => { epochEndCalled = true; },
                onTrainBegin: () => { trainBeginCalled = true; },
                onTrainEnd: () => { trainEndCalled = true; }
            }
        });

        if (!epochBeginCalled) throw new Error('onEpochBegin not called');
        if (!epochEndCalled) throw new Error('onEpochEnd not called');
        if (!trainBeginCalled) throw new Error('onTrainBegin not called');
        if (!trainEndCalled) throw new Error('onTrainEnd not called');
    });

    // === P0.3: Checkpoint Config ===
    console.log(chalk.cyan.bold('\n━━━ P0.3: Checkpoint Config ━━━\n'));

    await test('Checkpoint config accepted', async () => {
        const result = await tf.train({
            layers: [
                { type: 'dense', units: 4, activation: 'relu', inputShape: [2] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 20, features: 2, type: 'binary' },
            fit: { epochs: 2, verbose: false },
            checkpoint: {
                enabled: true,
                everyNEpoch: 1,
                key: 'test-checkpoint',
                includeOptimizer: true
            }
        });

        if (!result.model) throw new Error('No model returned');
        if (result.finalEpoch !== 2) throw new Error('finalEpoch not set');
    });

    // === P0.4: Config Validation ===
    console.log(chalk.cyan.bold('\n━━━ P0.4: Config Validation ━━━\n'));

    await test('Missing layers throws error', async () => {
        try {
            await tf.train({ data: { samples: 10, features: 5 } });
            throw new Error('Should have thrown');
        } catch (e) {
            if (!e.message.includes('layers')) throw e;
        }
    });

    await test('Unknown layer type throws error', async () => {
        try {
            await tf.train({
                layers: [{ type: 'unknown_layer', units: 10 }],
                data: { samples: 10, features: 5 }
            });
            throw new Error('Should have thrown');
        } catch (e) {
            if (!e.message.includes('unknown')) throw e;
        }
    });

    await test('inputShape mismatch throws error', async () => {
        try {
            await tf.train({
                layers: [
                    { type: 'dense', units: 10, inputShape: [100] }
                ],
                data: { samples: 10, features: 5 }
            });
            throw new Error('Should have thrown');
        } catch (e) {
            if (!e.message.includes('mismatch')) throw e;
        }
    });

    // === Model Complexity Analysis ===
    console.log(chalk.cyan.bold('\n━━━ Model Complexity Analysis ━━━\n'));

    await test('analyzeModelComplexity() works', async () => {
        const analysis = await tf.analyzeModelComplexity({
            layers: [
                { type: 'dense', units: 128, inputShape: [10] },
                { type: 'dense', units: 64 },
                { type: 'dense', units: 1 }
            ],
            data: { samples: 1000, features: 10 },
            fit: { epochs: 10, batchSize: 32 }
        });

        console.log(chalk.gray(`    → Estimated params: ${analysis.estimatedParams.toLocaleString()}`));
        console.log(chalk.gray(`    → Workload: ${analysis.workload.toFixed(2)}M ops`));
        console.log(chalk.gray(`    → Recommendation: ${analysis.recommendation}`));

        if (!analysis.recommendation) throw new Error('No recommendation');
    });

    await test('Large model recommends webgpu', async () => {
        const analysis = await tf.analyzeModelComplexity({
            layers: [
                { type: 'dense', units: 1024, inputShape: [512] },
                { type: 'dense', units: 512 },
                { type: 'dense', units: 256 },
                { type: 'dense', units: 10 }
            ],
            data: { samples: 10000, features: 512 },
            fit: { epochs: 50, batchSize: 256 }
        });

        console.log(chalk.gray(`    → Estimated params: ${analysis.estimatedParams.toLocaleString()}`));
        console.log(chalk.gray(`    → Recommendation: ${analysis.recommendation}`));

        if (analysis.recommendation !== 'webgpu') throw new Error('Should recommend webgpu for large model');
    });

    await test('Small model recommends wasm', async () => {
        const analysis = await tf.analyzeModelComplexity({
            layers: [
                { type: 'dense', units: 8, inputShape: [4] },
                { type: 'dense', units: 1 }
            ],
            data: { samples: 100, features: 4 },
            fit: { epochs: 5, batchSize: 16 }
        });

        console.log(chalk.gray(`    → Estimated params: ${analysis.estimatedParams.toLocaleString()}`));
        console.log(chalk.gray(`    → Recommendation: ${analysis.recommendation}`));

        if (analysis.recommendation !== 'wasm') throw new Error('Should recommend wasm for small model');
    });

    // === Streaming Predict ===
    console.log(chalk.cyan.bold('\n━━━ Streaming Predict ━━━\n'));

    await test('predictStream() yields batches', async () => {
        const result = await tf.train({
            layers: [
                { type: 'dense', units: 4, inputShape: [3] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 20, features: 3, type: 'binary' },
            fit: { epochs: 1, verbose: false }
        });

        const inputs = Array.from({ length: 100 }, () => [1, 2, 3]);
        let batchCount = 0;
        let totalPredictions = 0;

        for await (const batch of tf.predictStream(result.model, inputs, { batchSize: 32 })) {
            batchCount++;
            totalPredictions += batch.predictions.length;
            console.log(chalk.gray(`    → Batch ${batch.batchIndex + 1}/${batch.totalBatches} (${(batch.progress * 100).toFixed(0)}%)`));
        }

        if (batchCount !== 4) throw new Error(`Expected 4 batches, got ${batchCount}`);
        if (totalPredictions !== 100) throw new Error(`Expected 100 predictions, got ${totalPredictions}`);
    });

    // === Extended getInfo ===
    console.log(chalk.cyan.bold('\n━━━ Extended getInfo ━━━\n'));

    await test('getInfo() includes uptime and actualBackend', async () => {
        const info = await tf.getInfo();

        console.log(chalk.gray(`    → Backend: ${info.backend}`));
        console.log(chalk.gray(`    → Uptime: ${formatDuration(info.uptime)}`));
        console.log(chalk.gray(`    → Actual Backend: ${info.actualBackend}`));

        if (info.uptime === undefined) throw new Error('No uptime');
        if (!info.actualBackend) throw new Error('No actualBackend');
    });

    // === Cleanup ===
    console.log(chalk.cyan.bold('\n━━━ Cleanup ━━━\n'));

    await test('close()', async () => {
        await tf.close();
        if (tf.isReady()) throw new Error('Should not be ready');
    });

    // === Summary ===
    console.log('');
    console.log(chalk.gray('─'.repeat(60)));
    console.log('');
    console.log(chalk.bold('Results:'), chalk.green(`${passed} passed`), '/', chalk.red(`${failed} failed`));
    console.log('');

    if (failed > 0) {
        console.log(chalk.red.bold('❌ Some tests failed!'));
        process.exit(1);
    } else {
        console.log(chalk.green.bold('✅ All new feature tests passed!'));
    }
}

testNewFeatures().catch(err => {
    console.error(chalk.red.bold('Test crashed:'), err.message);
    process.exit(1);
});
