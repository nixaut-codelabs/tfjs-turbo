/**
 * Example 12: Constants & Exports
 * Tests: All exported constants and utility functions
 * 
 * Run: bun examples/12_constants_exports.js
 */

import {
    // Main class
    TensorFlow,

    // Utility classes
    Logger,
    Profiler,
    BucketManager,

    // Constants
    VALID_BACKENDS,
    LAYER_TYPES,
    OPTIMIZERS,
    DEFAULT_OPTIONS,
    DEFAULT_TRAIN_CONFIG,
    DEFAULT_TEXT_BUCKETS,
    DEFAULT_IMAGE_BUCKETS,
    DEFAULT_AUDIO_BUCKETS,

    // Utility functions
    getSystemInfo,
    formatBytes,
    formatDuration
} from '../src/index.js';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 12: Constants & Exports');
console.log('═══════════════════════════════════════════════════════════\n');

let passed = 0;
let failed = 0;

// Test 1: TensorFlow class exists
console.log('🧪 Test 1: TensorFlow class');
if (typeof TensorFlow === 'function') {
    console.log('   ✓ TensorFlow class exported\n');
    passed++;
} else {
    console.log('   ✗ TensorFlow not exported\n');
    failed++;
}

// Test 2: Logger class
console.log('🧪 Test 2: Logger class');
const logger = new Logger(true, true);
if (typeof logger.info === 'function') {
    console.log('   ✓ Logger class works\n');
    passed++;
} else {
    console.log('   ✗ Logger failed\n');
    failed++;
}

// Test 3: Profiler class
console.log('🧪 Test 3: Profiler class');
const profiler = new Profiler();
if (typeof profiler.start === 'function') {
    console.log('   ✓ Profiler class works\n');
    passed++;
} else {
    console.log('   ✗ Profiler failed\n');
    failed++;
}

// Test 4: BucketManager class
console.log('🧪 Test 4: BucketManager class');
const bm = new BucketManager();
if (typeof bm.selectTextBucket === 'function') {
    console.log('   ✓ BucketManager class works\n');
    passed++;
} else {
    console.log('   ✗ BucketManager failed\n');
    failed++;
}

// Test 5: VALID_BACKENDS constant
console.log('🧪 Test 5: VALID_BACKENDS');
console.log(`   Backends: [${VALID_BACKENDS.join(', ')}]`);
if (VALID_BACKENDS.includes('wasm') && VALID_BACKENDS.includes('webgpu')) {
    console.log('   ✓ VALID_BACKENDS correct\n');
    passed++;
} else {
    console.log('   ✗ VALID_BACKENDS incomplete\n');
    failed++;
}

// Test 6: LAYER_TYPES constant
console.log('🧪 Test 6: LAYER_TYPES');
console.log(`   Layers: [${LAYER_TYPES.slice(0, 5).join(', ')}, ...]`);
if (LAYER_TYPES.includes('dense') && LAYER_TYPES.includes('conv2d')) {
    console.log('   ✓ LAYER_TYPES correct\n');
    passed++;
} else {
    console.log('   ✗ LAYER_TYPES incomplete\n');
    failed++;
}

// Test 7: OPTIMIZERS constant
console.log('🧪 Test 7: OPTIMIZERS');
console.log(`   Optimizers: [${OPTIMIZERS.join(', ')}]`);
if (OPTIMIZERS.includes('adam') && OPTIMIZERS.includes('sgd')) {
    console.log('   ✓ OPTIMIZERS correct\n');
    passed++;
} else {
    console.log('   ✗ OPTIMIZERS incomplete\n');
    failed++;
}

// Test 8: DEFAULT_OPTIONS
console.log('🧪 Test 8: DEFAULT_OPTIONS');
console.log(`   Default backend: ${DEFAULT_OPTIONS.backend}`);
console.log(`   Default verbose: ${DEFAULT_OPTIONS.verbose}`);
if (DEFAULT_OPTIONS.backend && typeof DEFAULT_OPTIONS.verbose === 'boolean') {
    console.log('   ✓ DEFAULT_OPTIONS defined\n');
    passed++;
} else {
    console.log('   ✗ DEFAULT_OPTIONS incomplete\n');
    failed++;
}

// Test 9: DEFAULT_TRAIN_CONFIG
console.log('🧪 Test 9: DEFAULT_TRAIN_CONFIG');
console.log(`   Default epochs: ${DEFAULT_TRAIN_CONFIG.epochs}`);
console.log(`   Default batchSize: ${DEFAULT_TRAIN_CONFIG.batchSize}`);
if (DEFAULT_TRAIN_CONFIG.epochs && DEFAULT_TRAIN_CONFIG.batchSize) {
    console.log('   ✓ DEFAULT_TRAIN_CONFIG defined\n');
    passed++;
} else {
    console.log('   ✗ DEFAULT_TRAIN_CONFIG incomplete\n');
    failed++;
}

// Test 10: Bucket constants
console.log('🧪 Test 10: Bucket constants');
console.log(`   Text buckets: [${DEFAULT_TEXT_BUCKETS.join(', ')}]`);
console.log(`   Image buckets: ${DEFAULT_IMAGE_BUCKETS.length} sizes`);
console.log(`   Audio buckets: [${DEFAULT_AUDIO_BUCKETS.join(', ')}]`);
if (DEFAULT_TEXT_BUCKETS.length > 0 && DEFAULT_IMAGE_BUCKETS.length > 0) {
    console.log('   ✓ Bucket constants defined\n');
    passed++;
} else {
    console.log('   ✗ Bucket constants missing\n');
    failed++;
}

// Test 11: getSystemInfo()
console.log('🧪 Test 11: getSystemInfo()');
const sysInfo = getSystemInfo();
console.log(`   Runtime: ${sysInfo.runtime}`);
console.log(`   Version: ${sysInfo.version}`);
console.log(`   Platform: ${sysInfo.platform}`);
if (sysInfo.runtime && sysInfo.cpus > 0) {
    console.log('   ✓ getSystemInfo works\n');
    passed++;
} else {
    console.log('   ✗ getSystemInfo failed\n');
    failed++;
}

// Test 12: formatBytes()
console.log('🧪 Test 12: formatBytes()');
const kb = formatBytes(1024);
const mb = formatBytes(1024 * 1024 * 5.5);
console.log(`   1024 bytes: ${kb}`);
console.log(`   5.5MB: ${mb}`);
if (kb === '1.0 KB' && mb.includes('MB')) {
    console.log('   ✓ formatBytes works\n');
    passed++;
} else {
    console.log('   ✗ formatBytes failed\n');
    failed++;
}

// Test 13: formatDuration()
console.log('🧪 Test 13: formatDuration()');
const ms = formatDuration(500);
const s = formatDuration(2500);
console.log(`   500ms: ${ms}`);
console.log(`   2500ms: ${s}`);
if (ms === '500ms' && s === '2.50s') {
    console.log('   ✓ formatDuration works\n');
    passed++;
} else {
    console.log('   ✗ formatDuration failed\n');
    failed++;
}

// Summary
console.log('═══════════════════════════════════════════════════════════');
console.log(`  Results: ${passed} passed, ${failed} failed`);
console.log('═══════════════════════════════════════════════════════════\n');

if (failed > 0) process.exit(1);
