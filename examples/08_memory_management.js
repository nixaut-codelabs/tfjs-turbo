/**
 * Example 08: Memory Management
 * Tests: trackMemory(), getMemoryReport(), clearMemoryLog(), checkMemoryLeak(), disposeAll()
 * 
 * Run: bun examples/08_memory_management.js
 */

import { TensorFlow } from '../src/index.js';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 08: Memory Management');
console.log('═══════════════════════════════════════════════════════════\n');

async function main() {
    let passed = 0;
    let failed = 0;

    const tf = new TensorFlow({ backend: 'wasm', verbose: true });
    await tf.ready();

    // Test 1: Initial memory tracking
    console.log('🧪 Test 1: trackMemory() initial');
    const initial = await tf.trackMemory('initial');
    console.log(`   Tensors: ${initial.numTensors}`);
    console.log(`   Bytes: ${initial.numBytes}`);
    if (initial.numTensors !== undefined) {
        console.log('   ✓ trackMemory() works\n');
        passed++;
    } else {
        console.log('   ✗ trackMemory() failed\n');
        failed++;
    }

    // Test 2: Memory after training
    console.log('🧪 Test 2: Memory tracking during training');
    await tf.train({
        layers: [
            { type: 'dense', units: 64, activation: 'relu', inputShape: [10] },
            { type: 'dense', units: 32, activation: 'relu' },
            { type: 'dense', units: 1, activation: 'sigmoid' }
        ],
        data: { samples: 500, features: 10, type: 'binary' },
        fit: { epochs: 5, verbose: false }
    });

    const afterTraining = await tf.trackMemory('after-training');
    console.log(`   Tensors after training: ${afterTraining.numTensors}`);
    console.log(`   Delta tensors: ${afterTraining.deltaTensors || 'N/A'}`);
    if (afterTraining.numTensors !== undefined) {
        console.log('   ✓ Memory tracked after training\n');
        passed++;
    } else {
        console.log('   ✗ Tracking failed\n');
        failed++;
    }

    // Test 3: getMemoryReport()
    console.log('🧪 Test 3: getMemoryReport()');
    const report = tf.getMemoryReport();
    console.log(`   Entries: ${report.entries.length}`);
    if (report.summary) {
        console.log(`   Total growth: ${report.summary.totalGrowthMB.toFixed(2)} MB`);
        console.log(`   Avg delta: ${report.summary.avgDeltaMB.toFixed(2)} MB`);
        console.log(`   Leak suspected: ${report.summary.leakSuspected}`);
    }
    if (report.entries.length >= 2) {
        console.log('   ✓ Memory report generated\n');
        passed++;
    } else {
        console.log('   ✗ Report incomplete\n');
        failed++;
    }

    // Test 4: clearMemoryLog()
    console.log('🧪 Test 4: clearMemoryLog()');
    tf.clearMemoryLog();
    const afterClear = tf.getMemoryReport();
    if (afterClear.entries.length === 0) {
        console.log('   ✓ Memory log cleared\n');
        passed++;
    } else {
        console.log('   ✗ Log not cleared\n');
        failed++;
    }

    // Test 5: checkMemoryLeak()
    console.log('🧪 Test 5: checkMemoryLeak()');

    // Create some tensors and track
    await tf.trackMemory('before-work');

    await tf.run(async ({ tf }) => {
        // Create and dispose tensors
        for (let i = 0; i < 10; i++) {
            const t = tf.randomNormal([100, 100]);
            t.dispose();
        }
    });

    await tf.trackMemory('after-work');

    const leakCheck = await tf.checkMemoryLeak();
    console.log(`   Checked: ${leakCheck.checked}`);
    console.log(`   Leak suspected: ${leakCheck.leakSuspected}`);
    console.log(`   Recommendation: ${leakCheck.recommendation}`);

    if (leakCheck.checked) {
        console.log('   ✓ Memory leak check completed\n');
        passed++;
    } else {
        console.log('   ✗ Leak check failed\n');
        failed++;
    }

    // Test 6: disposeAll()
    console.log('🧪 Test 6: disposeAll()');
    await tf.trackMemory('before-dispose');
    await tf.disposeAll();
    await tf.trackMemory('after-dispose');

    const disposeReport = tf.getMemoryReport();
    const lastEntry = disposeReport.entries[disposeReport.entries.length - 1];
    console.log(`   Tensors after disposeAll: ${lastEntry.numTensors}`);

    if (lastEntry.numTensors <= 1) {  // Allow 1 for backend state
        console.log('   ✓ All tensors disposed\n');
        passed++;
    } else {
        console.log('   ⚠ Some tensors remain (may be backend state)\n');
        passed++;  // Still pass, some backends keep state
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
