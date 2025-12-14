/**
 * Example 06: Inference - predict() and predictStream()
 * Tests: predict(), predictStream(), evaluate()
 * 
 * Run: bun examples/06_inference.js
 */

import { TensorFlow } from '../src/index.js';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 06: Inference - predict() and predictStream()');
console.log('═══════════════════════════════════════════════════════════\n');

async function main() {
    let passed = 0;
    let failed = 0;

    const tf = new TensorFlow({ backend: 'wasm', verbose: true });
    await tf.ready();

    // Train a model first
    console.log('📦 Training a model for inference tests...\n');
    const result = await tf.train({
        layers: [
            { type: 'dense', units: 16, activation: 'relu', inputShape: [4] },
            { type: 'dense', units: 8, activation: 'relu' },
            { type: 'dense', units: 1, activation: 'sigmoid' }
        ],
        compile: { optimizer: 'adam', loss: 'binaryCrossentropy', metrics: ['accuracy'] },
        data: { samples: 200, features: 4, type: 'binary' },
        fit: { epochs: 10, verbose: false }
    });

    // Test 1: Single prediction
    console.log('🧪 Test 1: Single prediction');
    const singleInput = [[0.5, 0.5, 0.5, 0.5]];
    const singlePred = await tf.predict(result.model, singleInput);

    console.log(`   Input: [${singleInput[0].join(', ')}]`);
    console.log(`   Output: ${singlePred[0][0].toFixed(6)}`);

    if (singlePred.length === 1 && singlePred[0][0] >= 0 && singlePred[0][0] <= 1) {
        console.log('   ✓ Single prediction valid\n');
        passed++;
    } else {
        console.log('   ✗ Single prediction invalid\n');
        failed++;
    }

    // Test 2: Batch prediction
    console.log('🧪 Test 2: Batch prediction (10 samples)');
    const batchInputs = Array.from({ length: 10 }, () =>
        [Math.random(), Math.random(), Math.random(), Math.random()]
    );
    const batchPreds = await tf.predict(result.model, batchInputs);

    console.log(`   Input samples: ${batchInputs.length}`);
    console.log(`   Output samples: ${batchPreds.length}`);
    console.log(`   First 3 predictions: [${batchPreds.slice(0, 3).map(p => p[0].toFixed(4)).join(', ')}]`);

    if (batchPreds.length === 10) {
        console.log('   ✓ Batch prediction correct\n');
        passed++;
    } else {
        console.log('   ✗ Batch prediction incorrect\n');
        failed++;
    }

    // Test 3: predictStream
    console.log('🧪 Test 3: predictStream (100 samples, batch size 25)');
    const streamInputs = Array.from({ length: 100 }, () =>
        [Math.random(), Math.random(), Math.random(), Math.random()]
    );

    let batchCount = 0;
    let totalPredictions = 0;

    for await (const batch of tf.predictStream(result.model, streamInputs, { batchSize: 25 })) {
        batchCount++;
        totalPredictions += batch.predictions.length;
        console.log(`   Batch ${batch.batchIndex + 1}/${batch.totalBatches}: ${batch.predictions.length} preds, progress: ${(batch.progress * 100).toFixed(0)}%`);
    }

    console.log(`   Total batches: ${batchCount}`);
    console.log(`   Total predictions: ${totalPredictions}`);

    if (batchCount === 4 && totalPredictions === 100) {
        console.log('   ✓ predictStream correct\n');
        passed++;
    } else {
        console.log('   ✗ predictStream incorrect\n');
        failed++;
    }

    // Test 4: predictStream with early break
    console.log('🧪 Test 4: predictStream with early break');
    let earlyStopBatches = 0;

    for await (const batch of tf.predictStream(result.model, streamInputs, { batchSize: 20 })) {
        earlyStopBatches++;
        if (batch.progress >= 0.5) break;  // Stop at 50%
    }

    console.log(`   Stopped after ${earlyStopBatches} batches (at ~50%)`);

    if (earlyStopBatches < 5) {
        console.log('   ✓ Early break works\n');
        passed++;
    } else {
        console.log('   ✗ Early break failed\n');
        failed++;
    }

    // Test 5: evaluate
    console.log('🧪 Test 5: evaluate()');
    const xTest = Array.from({ length: 50 }, () =>
        [Math.random(), Math.random(), Math.random(), Math.random()]
    );
    const yTest = Array.from({ length: 50 }, () => [Math.round(Math.random())]);

    const evalResult = await tf.evaluate(result.model, xTest, yTest, {
        batchSize: 32,
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
    });

    console.log(`   Loss: ${evalResult.loss.toFixed(4)}`);
    console.log(`   Accuracy: ${(evalResult.accuracy * 100).toFixed(1)}%`);

    if (typeof evalResult.loss === 'number' && typeof evalResult.accuracy === 'number') {
        console.log('   ✓ evaluate() returns metrics\n');
        passed++;
    } else {
        console.log('   ✗ evaluate() failed\n');
        failed++;
    }

    await tf.close();

    // Summary
    console.log('═══════════════════════════════════════════════════════════');
    console.log(`  Results: ${passed} passed, ${failed} failed`);
    console.log('═══════════════════════════════════════════════════════════\n');

    if (failed > 0) process.exit(1);
}

main().catch(err => {
    console.error('❌ Example failed:', err.message);
    process.exit(1);
});
