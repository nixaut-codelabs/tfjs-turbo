/**
 * Example 05: Model Save/Load & IO
 * Tests: save(), load(), summary(), printSummary()
 * 
 * Run: bun examples/05_model_io.js
 */

import { TensorFlow } from '../src/index.js';
import { existsSync, rmSync } from 'fs';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 05: Model Save/Load & IO');
console.log('═══════════════════════════════════════════════════════════\n');

const MODEL_PATH = './example-05-model';

async function main() {
    let passed = 0;
    let failed = 0;

    // Clean up from previous runs
    if (existsSync(MODEL_PATH)) {
        rmSync(MODEL_PATH, { recursive: true, force: true });
    }

    const tf = new TensorFlow({ backend: 'wasm', verbose: true });
    await tf.ready();

    // Train a simple model
    console.log('📦 Training a model...\n');
    const result = await tf.train({
        layers: [
            { type: 'dense', units: 32, activation: 'relu', inputShape: [8] },
            { type: 'dense', units: 16, activation: 'relu' },
            { type: 'dense', units: 3, activation: 'softmax' }
        ],
        compile: {
            optimizer: 'adam',
            loss: 'categoricalCrossentropy',
            metrics: ['accuracy']
        },
        data: {
            samples: 100,
            features: 8,
            type: 'multiclass',
            numClasses: 3
        },
        fit: { epochs: 5, verbose: false }
    });

    // Test 1: Summary
    console.log('🧪 Test 1: summary()');
    const summary = await tf.summary(result.model);
    console.log(`   Total params: ${summary.totalParams.toLocaleString()}`);
    console.log(`   Trainable: ${summary.trainableParams.toLocaleString()}`);
    console.log(`   Layers: ${summary.layers.length}`);

    if (summary.totalParams > 0 && summary.layers.length === 3) {
        console.log('   ✓ Summary correct\n');
        passed++;
    } else {
        console.log('   ✗ Summary incorrect\n');
        failed++;
    }

    // Test 2: printSummary (visual check)
    console.log('🧪 Test 2: printSummary()');
    await tf.printSummary(result.model);
    console.log('   ✓ printSummary completed\n');
    passed++;

    // Test 3: Save model
    console.log('🧪 Test 3: save()');
    const saveResult = tf.save(result.model, MODEL_PATH);
    console.log(`   Model path: ${saveResult.modelPath}`);
    console.log(`   Weights path: ${saveResult.weightsPath}`);
    console.log(`   Size: ${saveResult.size} bytes`);

    if (existsSync(saveResult.modelPath) && existsSync(saveResult.weightsPath)) {
        console.log('   ✓ Model saved to filesystem\n');
        passed++;
    } else {
        console.log('   ✗ Model files not created\n');
        failed++;
    }

    // Test 4: Load model
    console.log('🧪 Test 4: load()');
    const loadedModel = tf.load(MODEL_PATH);

    if (loadedModel.topology && loadedModel.weightData) {
        console.log(`   Loaded weight data: ${loadedModel.weightData.length} bytes`);
        console.log('   ✓ Model loaded from filesystem\n');
        passed++;
    } else {
        console.log('   ✗ Model not loaded correctly\n');
        failed++;
    }

    // Test 5: Predict with loaded model
    console.log('🧪 Test 5: Predict with loaded model');
    const testInput = [[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]];
    const preds = await tf.predict(loadedModel, testInput);

    const probSum = preds[0].reduce((a, b) => a + b, 0);
    console.log(`   Probabilities: [${preds[0].map(p => p.toFixed(4)).join(', ')}]`);
    console.log(`   Sum: ${probSum.toFixed(4)}`);

    if (Math.abs(probSum - 1) < 0.01) {
        console.log('   ✓ Softmax probabilities sum to 1\n');
        passed++;
    } else {
        console.log('   ✗ Probabilities do not sum to 1\n');
        failed++;
    }

    await tf.close();

    // Cleanup
    try {
        rmSync(MODEL_PATH, { recursive: true, force: true });
        console.log('   🧹 Cleanup completed');
    } catch { }

    // Summary
    console.log('\n═══════════════════════════════════════════════════════════');
    console.log(`  Results: ${passed} passed, ${failed} failed`);
    console.log('═══════════════════════════════════════════════════════════\n');

    if (failed > 0) process.exit(1);
}

main().catch(err => {
    console.error('❌ Example failed:', err.message);
    process.exit(1);
});
