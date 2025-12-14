/**
 * Example 01: Basic Lifecycle
 * Tests: constructor, ready(), close(), isReady(), getOptions(), getActualBackend()
 * 
 * Run: bun examples/01_basic_lifecycle.js
 */

import { TensorFlow, getSystemInfo } from '../src/index.js';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 01: Basic Lifecycle');
console.log('═══════════════════════════════════════════════════════════\n');

// Display system info
const sysInfo = getSystemInfo();
console.log('📊 System Info:');
console.log(`   Runtime: ${sysInfo.runtime} ${sysInfo.version}`);
console.log(`   Platform: ${sysInfo.platform} (${sysInfo.arch})`);
console.log(`   CPU: ${sysInfo.cpuModel}`);
console.log(`   Cores: ${sysInfo.cpus}`);
console.log(`   Memory: ${(sysInfo.memory / 1024).toFixed(1)} GB\n`);

async function main() {
    let passed = 0;
    let failed = 0;

    // Test 1: Constructor with options
    console.log('🧪 Test 1: Constructor with options');
    const tf = new TensorFlow({
        backend: 'wasm',
        verbose: true,
        timeout: 30000
    });
    const options = tf.getOptions();
    if (options.backend === 'wasm' && options.verbose === true) {
        console.log('   ✓ Options correctly set\n');
        passed++;
    } else {
        console.log('   ✗ Options not set correctly\n');
        failed++;
    }

    // Test 2: isReady before initialization
    console.log('🧪 Test 2: isReady() before initialization');
    if (!tf.isReady()) {
        console.log('   ✓ isReady() returns false before ready()\n');
        passed++;
    } else {
        console.log('   ✗ isReady() should return false\n');
        failed++;
    }

    // Test 3: ready() initialization
    console.log('🧪 Test 3: ready() initialization');
    const startTime = Date.now();
    await tf.ready();
    const initTime = Date.now() - startTime;
    console.log(`   ⏱ Initialization time: ${initTime}ms`);
    if (tf.isReady()) {
        console.log('   ✓ ready() completed successfully\n');
        passed++;
    } else {
        console.log('   ✗ ready() failed\n');
        failed++;
    }

    // Test 4: getActualBackend()
    console.log('🧪 Test 4: getActualBackend()');
    const actualBackend = tf.getActualBackend();
    console.log(`   Backend: ${actualBackend}`);
    if (actualBackend === 'wasm') {
        console.log('   ✓ Backend correctly initialized\n');
        passed++;
    } else {
        console.log('   ✗ Unexpected backend\n');
        failed++;
    }

    // Test 5: getInfo()
    console.log('🧪 Test 5: getInfo()');
    const info = await tf.getInfo();
    console.log(`   TensorFlow.js: v${info.version}`);
    console.log(`   Backend: ${info.backend}`);
    console.log(`   Tensors: ${info.memory?.numTensors || 0}`);
    if (info.version && info.backend) {
        console.log('   ✓ getInfo() returns runtime info\n');
        passed++;
    } else {
        console.log('   ✗ getInfo() incomplete\n');
        failed++;
    }

    // Test 6: close()
    console.log('🧪 Test 6: close()');
    await tf.close();
    console.log('   ✓ close() completed\n');
    passed++;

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
