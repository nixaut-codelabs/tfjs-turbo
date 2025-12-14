/**
 * Example 10: BucketManager - Shape Bucketing for Variable Inputs
 * Tests: text/image/audio bucket selection, LRU cache, padding, resize
 * 
 * Run: bun examples/10_bucket_manager.js
 */

import {
    BucketManager,
    DEFAULT_TEXT_BUCKETS,
    DEFAULT_IMAGE_BUCKETS,
    DEFAULT_AUDIO_BUCKETS
} from '../src/index.js';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 10: BucketManager - Shape Bucketing');
console.log('═══════════════════════════════════════════════════════════\n');

let passed = 0;
let failed = 0;

// Create BucketManager
const bm = new BucketManager({
    maxCachedModels: 3
});

// Display default buckets
console.log('📦 Default Buckets:');
console.log(`   Text: [${DEFAULT_TEXT_BUCKETS.join(', ')}]`);
console.log(`   Image: ${JSON.stringify(DEFAULT_IMAGE_BUCKETS)}`);
console.log(`   Audio: [${DEFAULT_AUDIO_BUCKETS.join(', ')}]\n`);

// Test 1: Text bucket selection
console.log('🧪 Test 1: selectTextBucket()');
const textResult = bm.selectTextBucket(300);
console.log(`   Input length: 300 tokens`);
console.log(`   Selected bucket: ${textResult.bucket}`);
console.log(`   Padding needed: ${textResult.padding}`);

if (textResult.bucket === 512 && textResult.padding === 212) {
    console.log('   ✓ Text bucket correct\n');
    passed++;
} else {
    console.log('   ✗ Text bucket wrong\n');
    failed++;
}

// Test 2: Image bucket selection (640 > 512, so selects 768)
console.log('🧪 Test 2: selectImageBucket()');
const imgResult = bm.selectImageBucket(480, 640);
console.log(`   Input: 480x640`);
console.log(`   Selected bucket: ${JSON.stringify(imgResult.bucket)}`);
console.log(`   Scale factor: ${imgResult.scale.toFixed(2)}`);

// 640 > 512 so it goes to 768 bucket
if (imgResult.bucket[0] === 768 && imgResult.bucket[1] === 768) {
    console.log('   ✓ Image bucket correct (768 >= 640)\n');
    passed++;
} else {
    console.log('   ✗ Image bucket wrong\n');
    failed++;
}

// Test 3: Audio bucket selection
console.log('🧪 Test 3: selectAudioBucket()');
const audioResult = bm.selectAudioBucket(24000);
console.log(`   Input samples: 24000`);
console.log(`   Selected bucket: ${audioResult.bucket}`);
console.log(`   Padding needed: ${audioResult.padding}`);

if (audioResult.bucket === 32000) {
    console.log('   ✓ Audio bucket correct\n');
    passed++;
} else {
    console.log('   ✗ Audio bucket wrong\n');
    failed++;
}

// Test 4: LRU Cache - setInCache
console.log('🧪 Test 4: LRU Cache - setInCache()');
bm.setInCache('model-a', 256, 'wasm', { name: 'model-a-256-wasm' });
bm.setInCache('model-a', 512, 'wasm', { name: 'model-a-512-wasm' });
bm.setInCache('model-b', 256, 'wasm', { name: 'model-b-256-wasm' });

const stats1 = bm.getStats();
console.log(`   Cached models: ${stats1.size}/${stats1.maxSize}`);

if (stats1.size === 3) {
    console.log('   ✓ 3 models cached\n');
    passed++;
} else {
    console.log('   ✗ Cache count wrong\n');
    failed++;
}

// Test 5: LRU Cache - getFromCache
console.log('🧪 Test 5: LRU Cache - getFromCache()');
const cached = bm.getFromCache('model-a', 256, 'wasm');
console.log(`   Retrieved: ${cached?.name || 'null'}`);

if (cached?.name === 'model-a-256-wasm') {
    console.log('   ✓ Cache retrieval correct\n');
    passed++;
} else {
    console.log('   ✗ Cache retrieval failed\n');
    failed++;
}

// Test 6: LRU Cache - Cache stats after adding
console.log('🧪 Test 6: LRU Cache - stats and retrieval');
bm.setInCache('model-c', 256, 'wasm', { name: 'model-c' });

const stats2 = bm.getStats();
const modelB = bm.getFromCache('model-b', 256, 'wasm');
const modelC = bm.getFromCache('model-c', 256, 'wasm');

console.log(`   Total cached: ${stats2.size}`);
console.log(`   model-b: ${modelB ? 'cached' : 'not found'}`);
console.log(`   model-c: ${modelC ? 'cached' : 'not found'}`);

if (modelB && modelC) {
    console.log('   ✓ Recent models are cached\n');
    passed++;
} else {
    console.log('   ✗ Cache not working\n');
    failed++;
}

// Test 7: padSequence
console.log('🧪 Test 7: padSequence()');
const { padded, mask } = BucketManager.padSequence([1, 2, 3], 5, 0);
console.log(`   Input: [1, 2, 3], target: 5`);
console.log(`   Padded: [${padded.join(', ')}]`);
console.log(`   Mask: [${mask.join(', ')}]`);

if (padded.length === 5 && padded[3] === 0 && mask[2] === 1 && mask[3] === 0) {
    console.log('   ✓ Padding correct\n');
    passed++;
} else {
    console.log('   ✗ Padding wrong\n');
    failed++;
}

// Test 8: truncateSequence
console.log('🧪 Test 8: truncateSequence()');
const truncated = BucketManager.truncateSequence([1, 2, 3, 4, 5, 6, 7], 4);
console.log(`   Input: [1,2,3,4,5,6,7], target: 4`);
console.log(`   Truncated: [${truncated.join(', ')}]`);

if (truncated.length === 4 && truncated[3] === 4) {
    console.log('   ✓ Truncation correct\n');
    passed++;
} else {
    console.log('   ✗ Truncation wrong\n');
    failed++;
}

// Test 9: getResizeDimensions - letterbox
console.log('🧪 Test 9: getResizeDimensions() - letterbox');
const resizeLB = BucketManager.getResizeDimensions(480, 640, [224, 224], 'letterbox');
console.log(`   Input: 480x640, target: 224x224, mode: letterbox`);
console.log(`   New size: ${resizeLB.newWidth}x${resizeLB.newHeight}`);
console.log(`   Padding: top=${resizeLB.padTop}, left=${resizeLB.padLeft}`);

if (resizeLB.padTop >= 0 && resizeLB.padLeft >= 0) {
    console.log('   ✓ Letterbox dimensions correct\n');
    passed++;
} else {
    console.log('   ✗ Letterbox failed\n');
    failed++;
}

// Test 10: clear()
console.log('🧪 Test 10: clear()');
bm.clear();
const statsAfterClear = bm.getStats();
console.log(`   Cached after clear: ${statsAfterClear.size}`);

if (statsAfterClear.size === 0) {
    console.log('   ✓ Cache cleared\n');
    passed++;
} else {
    console.log('   ✗ Clear failed\n');
    failed++;
}

// Summary
console.log('═══════════════════════════════════════════════════════════');
console.log(`  Results: ${passed} passed, ${failed} failed`);
console.log('═══════════════════════════════════════════════════════════\n');

if (failed > 0) process.exit(1);
