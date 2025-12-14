/**
 * Example 09: DataUtils - Data Preprocessing
 * Tests: normalize, trainTestSplit, shuffleArray, batchGenerator, oneHotEncode, accuracy, etc.
 * 
 * Run: bun examples/09_data_utils.js
 */

import {
    normalize,
    trainTestSplit,
    shuffleArray,
    batchGenerator,
    oneHotEncode,
    argMax,
    accuracy,
    confusionMatrix,
    classificationReport
} from '../src/index.js';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 09: DataUtils - Data Preprocessing');
console.log('═══════════════════════════════════════════════════════════\n');

let passed = 0;
let failed = 0;

// Test 1: normalize (minmax)
console.log('🧪 Test 1: normalize() with minmax');
const data = [[0, 100], [50, 50], [100, 0]];
const normalized = normalize(data, { method: 'minmax' });
console.log(`   Input: [[0,100], [50,50], [100,0]]`);
console.log(`   Output: [[${normalized[0].join(',')}], [${normalized[1].join(',')}], [${normalized[2].join(',')}]]`);

if (normalized[0][0] === 0 && normalized[0][1] === 1 && normalized[2][0] === 1) {
    console.log('   ✓ minmax normalization correct\n');
    passed++;
} else {
    console.log('   ✗ minmax normalization failed\n');
    failed++;
}

// Test 2: normalize (zscore)
console.log('🧪 Test 2: normalize() with zscore');
const data2 = [1, 2, 3, 4, 5];
const zscored = normalize(data2, { method: 'zscore' });
const mean = zscored.reduce((a, b) => a + b) / zscored.length;
console.log(`   Input: [1,2,3,4,5]`);
console.log(`   Output mean: ${mean.toFixed(6)}`);

if (Math.abs(mean) < 0.0001) {
    console.log('   ✓ zscore normalization (mean ≈ 0)\n');
    passed++;
} else {
    console.log('   ✗ zscore failed\n');
    failed++;
}

// Test 3: trainTestSplit
console.log('🧪 Test 3: trainTestSplit()');
const x = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
const y = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1];
const split = trainTestSplit(x, y, { testSize: 0.3, shuffle: true, seed: 42 });

console.log(`   Total: ${x.length}, Train: ${split.xTrain.length}, Test: ${split.xTest.length}`);

if (split.xTrain.length === 7 && split.xTest.length === 3) {
    console.log('   ✓ Split ratio correct (70/30)\n');
    passed++;
} else {
    console.log('   ✗ Split ratio incorrect\n');
    failed++;
}

// Test 4: shuffleArray with seed
console.log('🧪 Test 4: shuffleArray() with seed');
const arr1 = [1, 2, 3, 4, 5];
const arr2 = [1, 2, 3, 4, 5];
shuffleArray(arr1, 123);
shuffleArray(arr2, 123);

console.log(`   Shuffle 1: [${arr1.join(',')}]`);
console.log(`   Shuffle 2: [${arr2.join(',')}]`);

if (JSON.stringify(arr1) === JSON.stringify(arr2)) {
    console.log('   ✓ Same seed = same shuffle\n');
    passed++;
} else {
    console.log('   ✗ Seed not deterministic\n');
    failed++;
}

// Test 5: batchGenerator
console.log('🧪 Test 5: batchGenerator()');
const batchX = [1, 2, 3, 4, 5, 6, 7];
const batchY = ['a', 'b', 'c', 'd', 'e', 'f', 'g'];
const batches = batchGenerator(batchX, batchY, 3);

console.log(`   Data: 7 samples, batch size: 3`);
console.log(`   Total batches: ${batches.length}`);

let batchCount = 0;
for (const batch of batches) {
    batchCount++;
    console.log(`   Batch ${batch.batchIndex + 1}: x=[${batch.x.join(',')}], y=[${batch.y.join(',')}]`);
}

if (batchCount === 3) {
    console.log('   ✓ Batch generator works\n');
    passed++;
} else {
    console.log('   ✗ Batch count wrong\n');
    failed++;
}

// Test 6: oneHotEncode
console.log('🧪 Test 6: oneHotEncode()');
const labels = [0, 1, 2, 1, 0];
const encoded = oneHotEncode(labels, 3);

console.log(`   Labels: [${labels.join(',')}]`);
console.log(`   Encoded[0]: [${encoded[0].join(',')}] (should be [1,0,0])`);
console.log(`   Encoded[2]: [${encoded[2].join(',')}] (should be [0,0,1])`);

if (encoded[0][0] === 1 && encoded[2][2] === 1) {
    console.log('   ✓ One-hot encoding correct\n');
    passed++;
} else {
    console.log('   ✗ One-hot encoding failed\n');
    failed++;
}

// Test 7: argMax
console.log('🧪 Test 7: argMax()');
const probs = [0.1, 0.3, 0.6];
const maxIdx = argMax(probs);

console.log(`   Probabilities: [${probs.join(',')}]`);
console.log(`   argMax: ${maxIdx}`);

if (maxIdx === 2) {
    console.log('   ✓ argMax correct\n');
    passed++;
} else {
    console.log('   ✗ argMax failed\n');
    failed++;
}

// Test 8: accuracy
console.log('🧪 Test 8: accuracy()');
const preds = [[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.4, 0.6]];
const trueLabels = [[1, 0], [0, 1], [1, 0], [0, 1]];
const acc = accuracy(preds, trueLabels);

console.log(`   Accuracy: ${(acc * 100).toFixed(0)}%`);

if (acc === 1.0) {
    console.log('   ✓ 100% accuracy correct\n');
    passed++;
} else {
    console.log('   ✗ Accuracy calculation wrong\n');
    failed++;
}

// Test 9: confusionMatrix
console.log('🧪 Test 9: confusionMatrix()');
const cmPreds = [0, 1, 0, 1, 0];
const cmLabels = [0, 1, 1, 1, 0];
const cm = confusionMatrix(cmPreds, cmLabels, 2);

console.log(`   Confusion Matrix:`);
console.log(`   [${cm[0].join(', ')}]`);
console.log(`   [${cm[1].join(', ')}]`);

if (cm[0][0] === 2 && cm[1][1] === 2) {
    console.log('   ✓ Confusion matrix correct\n');
    passed++;
} else {
    console.log('   ✗ Confusion matrix wrong\n');
    failed++;
}

// Test 10: classificationReport
console.log('🧪 Test 10: classificationReport()');
const report = classificationReport(cmPreds, cmLabels, 2);

console.log(`   Class | Precision | Recall | F1`);
for (const r of report) {
    console.log(`   ${r.class}     | ${r.precision.toFixed(2)}      | ${r.recall.toFixed(2)}   | ${r.f1.toFixed(2)}`);
}

if (report.length === 2 && typeof report[0].f1 === 'number') {
    console.log('   ✓ Classification report generated\n');
    passed++;
} else {
    console.log('   ✗ Report failed\n');
    failed++;
}

// Summary
console.log('═══════════════════════════════════════════════════════════');
console.log(`  Results: ${passed} passed, ${failed} failed`);
console.log('═══════════════════════════════════════════════════════════\n');

if (failed > 0) process.exit(1);
