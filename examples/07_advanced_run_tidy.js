/**
 * Example 07: Advanced - run() and tidy()
 * Tests: run() with { tf }, tidy(), raw TensorFlow.js operations
 * 
 * Run: bun examples/07_advanced_run_tidy.js
 */

import { TensorFlow } from '../src/index.js';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 07: Advanced - run() and tidy()');
console.log('═══════════════════════════════════════════════════════════\n');

async function main() {
    let passed = 0;
    let failed = 0;

    const tf = new TensorFlow({ backend: 'wasm', verbose: true });
    await tf.ready();

    // Test 1: run() with { tf } destructuring
    console.log('🧪 Test 1: run() with { tf } destructuring');
    const sum = await tf.run(async ({ tf }) => {
        const a = tf.tensor([1, 2, 3, 4, 5]);
        const result = a.sum().dataSync()[0];
        a.dispose();
        return result;
    });

    console.log(`   Sum of [1,2,3,4,5] = ${sum}`);
    if (sum === 15) {
        console.log('   ✓ run() works correctly\n');
        passed++;
    } else {
        console.log('   ✗ run() failed\n');
        failed++;
    }

    // Test 2: run() with additional arguments
    console.log('🧪 Test 2: run() with additional arguments');
    const product = await tf.run(async ({ tf }, a, b) => {
        return a * b;
    }, 7, 6);

    console.log(`   7 * 6 = ${product}`);
    if (product === 42) {
        console.log('   ✓ Arguments passed correctly\n');
        passed++;
    } else {
        console.log('   ✗ Arguments not passed\n');
        failed++;
    }

    // Test 3: run() with tensor operations
    console.log('🧪 Test 3: run() with tensor operations');
    const matmulResult = await tf.run(async ({ tf }) => {
        const a = tf.tensor2d([[1, 2], [3, 4]]);
        const b = tf.tensor2d([[5, 6], [7, 8]]);
        const c = tf.matMul(a, b);
        const result = await c.array();
        a.dispose();
        b.dispose();
        c.dispose();
        return result;
    });

    console.log(`   MatMul result: [[${matmulResult[0].join(', ')}], [${matmulResult[1].join(', ')}]]`);
    // [[1,2],[3,4]] × [[5,6],[7,8]] = [[19,22],[43,50]]
    if (matmulResult[0][0] === 19 && matmulResult[1][1] === 50) {
        console.log('   ✓ Matrix multiplication correct\n');
        passed++;
    } else {
        console.log('   ✗ Matrix multiplication wrong\n');
        failed++;
    }

    // Test 4: tidy() for memory management
    console.log('🧪 Test 4: tidy() for automatic memory cleanup');
    const tidyResult = await tf.tidy(({ tf }) => {
        const a = tf.scalar(42);
        return a.dataSync()[0];
    });

    console.log(`   tidy() result: ${tidyResult}`);
    if (tidyResult === 42) {
        console.log('   ✓ tidy() works correctly\n');
        passed++;
    } else {
        console.log('   ✗ tidy() failed\n');
        failed++;
    }

    // Test 5: run() with async model operations
    console.log('🧪 Test 5: run() with model creation');
    const modelInfo = await tf.run(async ({ tf }) => {
        const model = tf.sequential();
        model.add(tf.layers.dense({ units: 10, inputShape: [5] }));
        model.add(tf.layers.dense({ units: 1 }));

        const weights = model.getWeights();
        const result = {
            layerCount: model.layers.length,
            weightsCount: weights.length
        };

        model.dispose();
        return result;
    });

    console.log(`   Layers: ${modelInfo.layerCount}, Weights: ${modelInfo.weightsCount}`);
    if (modelInfo.layerCount === 2 && modelInfo.weightsCount === 4) {
        console.log('   ✓ Model created in browser context\n');
        passed++;
    } else {
        console.log('   ✗ Model creation failed\n');
        failed++;
    }

    // Test 6: run() with IndexedDB access
    console.log('🧪 Test 6: run() with IndexedDB model listing');
    const models = await tf.run(async ({ tf }) => {
        const modelList = await tf.io.listModels();
        return Object.keys(modelList).length;
    });

    console.log(`   Models in IndexedDB: ${models}`);
    console.log('   ✓ IndexedDB access works\n');
    passed++;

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
