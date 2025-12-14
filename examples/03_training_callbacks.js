/**
 * Example 03: Training with Generated Data & Callbacks
 * Tests: train() with samples/features, callbacks, onEpochEnd, onTrainBegin/End
 * 
 * Run: bun examples/03_training_callbacks.js
 */

import { TensorFlow } from '../src/index.js';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 03: Training with Callbacks');
console.log('═══════════════════════════════════════════════════════════\n');

async function main() {
    let passed = 0;
    let failed = 0;

    const tf = new TensorFlow({ backend: 'wasm', verbose: true });
    await tf.ready();

    // Callback tracking
    const callbackEvents = {
        trainBegin: false,
        trainEnd: false,
        epochBeginCount: 0,
        epochEndCount: 0,
        losses: []
    };

    // Test 1: Train with all callbacks
    console.log('🧪 Test 1: Train with callback bridge\n');

    const result = await tf.train({
        layers: [
            { type: 'dense', units: 32, activation: 'relu', inputShape: [10] },
            { type: 'dense', units: 16, activation: 'relu' },
            { type: 'dense', units: 1, activation: 'sigmoid' }
        ],
        compile: {
            optimizer: 'adam',
            loss: 'binaryCrossentropy',
            metrics: ['accuracy']
        },
        data: {
            samples: 200,
            features: 10,
            type: 'binary'
        },
        fit: {
            epochs: 5,
            batchSize: 32,
            validationSplit: 0.2,
            verbose: false
        },
        callbacks: {
            onTrainBegin: () => {
                callbackEvents.trainBegin = true;
                console.log('   📢 onTrainBegin fired');
            },
            onTrainEnd: () => {
                callbackEvents.trainEnd = true;
                console.log('   📢 onTrainEnd fired');
            },
            onEpochBegin: (epoch) => {
                callbackEvents.epochBeginCount++;
            },
            onEpochEnd: (epoch, logs) => {
                callbackEvents.epochEndCount++;
                callbackEvents.losses.push(logs.loss);
                console.log(`   Epoch ${epoch + 1}/5 - loss: ${logs.loss.toFixed(4)}`);
            }
        }
    });

    console.log('');

    // Test 2: Verify onTrainBegin fired
    console.log('🧪 Test 2: onTrainBegin callback');
    if (callbackEvents.trainBegin) {
        console.log('   ✓ onTrainBegin was called\n');
        passed++;
    } else {
        console.log('   ✗ onTrainBegin was NOT called\n');
        failed++;
    }

    // Test 3: Verify onTrainEnd fired
    console.log('🧪 Test 3: onTrainEnd callback');
    if (callbackEvents.trainEnd) {
        console.log('   ✓ onTrainEnd was called\n');
        passed++;
    } else {
        console.log('   ✗ onTrainEnd was NOT called\n');
        failed++;
    }

    // Test 4: Verify epoch callbacks count
    console.log('🧪 Test 4: Epoch callbacks');
    console.log(`   onEpochBegin: ${callbackEvents.epochBeginCount} times`);
    console.log(`   onEpochEnd: ${callbackEvents.epochEndCount} times`);
    if (callbackEvents.epochEndCount === 5) {
        console.log('   ✓ All epoch callbacks fired\n');
        passed++;
    } else {
        console.log('   ✗ Missing epoch callbacks\n');
        failed++;
    }

    // Test 5: Verify loss values received
    console.log('🧪 Test 5: Loss values in callbacks');
    if (callbackEvents.losses.every(l => typeof l === 'number' && !isNaN(l))) {
        console.log(`   Losses: [${callbackEvents.losses.map(l => l.toFixed(4)).join(', ')}]`);
        console.log('   ✓ Valid loss values received\n');
        passed++;
    } else {
        console.log('   ✗ Invalid loss values\n');
        failed++;
    }

    // Test 6: Verify training result structure
    console.log('🧪 Test 6: Training result structure');
    const checks = [
        ['history.loss', Array.isArray(result.history.loss)],
        ['model.topology', !!result.model.topology],
        ['model.weightData', !!result.model.weightData],
        ['time', typeof result.time === 'number']
    ];

    let structureOk = true;
    for (const [field, ok] of checks) {
        console.log(`   ${ok ? '✓' : '✗'} ${field}`);
        if (!ok) structureOk = false;
    }

    if (structureOk) {
        console.log('   ✓ Result structure complete\n');
        passed++;
    } else {
        console.log('   ✗ Result structure incomplete\n');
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
