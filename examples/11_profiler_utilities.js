/**
 * Example 11: Profiler & Training Utilities
 * Tests: Profiler, createProgressCallback, createEarlyStopping, createLearningRateScheduler
 * 
 * Run: bun examples/11_profiler_utilities.js
 */

import {
    Profiler,
    createProgressCallback,
    createEarlyStopping,
    createLearningRateScheduler
} from '../src/index.js';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 11: Profiler & Training Utilities');
console.log('═══════════════════════════════════════════════════════════\n');

let passed = 0;
let failed = 0;

// ═══════════════════════════════════════════════════════════
// PROFILER TESTS
// ═══════════════════════════════════════════════════════════

const profiler = new Profiler();

// Test 1: start() and end()
console.log('🧪 Test 1: Profiler start() and end()');
profiler.start('test-operation');
await new Promise(r => setTimeout(r, 100)); // Simulate work
const entry = profiler.end('test-operation');

console.log(`   Label: ${entry.label}`);
console.log(`   Duration: ${entry.duration.toFixed(1)}ms`);

if (entry.duration >= 90 && entry.duration < 200) {
    console.log('   ✓ Duration measured correctly\n');
    passed++;
} else {
    console.log('   ✗ Duration incorrect\n');
    failed++;
}

// Test 2: measure() async
console.log('🧪 Test 2: Profiler measure()');
const { result, profile } = await profiler.measure('async-work', async () => {
    await new Promise(r => setTimeout(r, 50));
    return 42;
});

console.log(`   Result: ${result}`);
console.log(`   Duration: ${profile.duration.toFixed(1)}ms`);

if (result === 42 && profile.duration >= 40) {
    console.log('   ✓ measure() works\n');
    passed++;
} else {
    console.log('   ✗ measure() failed\n');
    failed++;
}

// Test 3: getEntries() and getSummary()
console.log('🧪 Test 3: getEntries() and getSummary()');
const entries = profiler.getEntries();
const summary = profiler.getSummary();

console.log(`   Entries: ${entries.length}`);
console.log(`   Summary keys: ${Object.keys(summary).join(', ')}`);

if (entries.length === 2 && summary['test-operation']) {
    console.log('   ✓ Entries and summary correct\n');
    passed++;
} else {
    console.log('   ✗ Data incorrect\n');
    failed++;
}

// Test 4: clear()
console.log('🧪 Test 4: Profiler clear()');
profiler.clear();
const afterClear = profiler.getEntries();

if (afterClear.length === 0) {
    console.log('   ✓ Profiler cleared\n');
    passed++;
} else {
    console.log('   ✗ Clear failed\n');
    failed++;
}

// ═══════════════════════════════════════════════════════════
// PROGRESS CALLBACK TESTS
// ═══════════════════════════════════════════════════════════

// Test 5: createProgressCallback
console.log('🧪 Test 5: createProgressCallback()');

const progressEvents = [];
const progressCallback = createProgressCallback({
    onEpochEnd: (epoch, logs) => {
        progressEvents.push({ epoch, logs });
    }
});

// Simulate training
progressCallback.onTrainBegin({});
progressCallback.onEpochBegin(0, {});
progressCallback.onEpochEnd(0, { loss: 0.5, acc: 0.7 });
progressCallback.onEpochBegin(1, {});
progressCallback.onEpochEnd(1, { loss: 0.3, acc: 0.8 });
progressCallback.onTrainEnd({});

console.log(`   Events captured: ${progressEvents.length}`);

if (progressEvents.length === 2 && progressEvents[0].logs.loss === 0.5) {
    console.log('   ✓ Progress callback works\n');
    passed++;
} else {
    console.log('   ✗ Callback failed\n');
    failed++;
}

// ═══════════════════════════════════════════════════════════
// EARLY STOPPING TESTS
// ═══════════════════════════════════════════════════════════

// Test 6: createEarlyStopping - improving loss
console.log('🧪 Test 6: EarlyStopping - improving loss');
const es1 = createEarlyStopping({ patience: 2, monitor: 'loss' });

es1.onEpochEnd(0, { loss: 0.5 });
es1.onEpochEnd(1, { loss: 0.4 });
es1.onEpochEnd(2, { loss: 0.3 });
const state1 = es1.getState();

console.log(`   Best loss: ${state1.bestValue}`);
console.log(`   At epoch: ${state1.bestEpoch}`);
console.log(`   Stopped: ${state1.stopped}`);

if (state1.bestValue === 0.3 && !state1.stopped) {
    console.log('   ✓ Continue when improving\n');
    passed++;
} else {
    console.log('   ✗ Logic wrong\n');
    failed++;
}

// Test 7: createEarlyStopping - trigger stop
console.log('🧪 Test 7: EarlyStopping - trigger stop');
const es2 = createEarlyStopping({ patience: 2, monitor: 'loss' });

es2.onEpochEnd(0, { loss: 0.3 });
es2.onEpochEnd(1, { loss: 0.4 }); // Worse
es2.onEpochEnd(2, { loss: 0.5 }); // Worse again
const result2 = es2.onEpochEnd(3, { loss: 0.6 }); // Trigger stop

console.log(`   Stop triggered: ${result2.stop}`);

if (result2.stop === true) {
    console.log('   ✓ Correctly stopped after patience exceeded\n');
    passed++;
} else {
    console.log('   ✗ Should have stopped\n');
    failed++;
}

// ═══════════════════════════════════════════════════════════
// LEARNING RATE SCHEDULER TESTS
// ═══════════════════════════════════════════════════════════

// Test 8: Step scheduler
console.log('🧪 Test 8: LR Scheduler - step');
const stepLR = createLearningRateScheduler({
    schedule: 'step',
    initialLR: 0.01,
    decayRate: 0.1,
    decaySteps: 5
});

const lr0 = stepLR(0);
const lr5 = stepLR(5);
const lr10 = stepLR(10);

console.log(`   Epoch 0: LR = ${lr0}`);
console.log(`   Epoch 5: LR = ${lr5}`);
console.log(`   Epoch 10: LR = ${lr10}`);

if (lr0 === 0.01 && lr5 === 0.001 && lr10 < lr5) {
    console.log('   ✓ Step decay correct\n');
    passed++;
} else {
    console.log('   ✗ Step decay wrong\n');
    failed++;
}

// Test 9: Exponential scheduler
console.log('🧪 Test 9: LR Scheduler - exponential');
const expLR = createLearningRateScheduler({
    schedule: 'exponential',
    initialLR: 0.01,
    decayRate: 0.9
});

const expLr0 = expLR(0);
const expLr1 = expLR(1);
const expLr5 = expLR(5);

console.log(`   Epoch 0: ${expLr0.toFixed(6)}`);
console.log(`   Epoch 1: ${expLr1.toFixed(6)}`);
console.log(`   Epoch 5: ${expLr5.toFixed(6)}`);

if (expLr0 > expLr1 && expLr1 > expLr5) {
    console.log('   ✓ Exponential decay correct\n');
    passed++;
} else {
    console.log('   ✗ Exponential decay wrong\n');
    failed++;
}

// Test 10: Cosine scheduler
console.log('🧪 Test 10: LR Scheduler - cosine');
const cosLR = createLearningRateScheduler({
    schedule: 'cosine',
    initialLR: 0.01,
    decaySteps: 10
});

const cosLr0 = cosLR(0);
const cosLr5 = cosLR(5);
const cosLr10 = cosLR(10);

console.log(`   Epoch 0: ${cosLr0.toFixed(6)}`);
console.log(`   Epoch 5 (midpoint): ${cosLr5.toFixed(6)}`);
console.log(`   Epoch 10 (end): ${cosLr10.toFixed(6)}`);

if (cosLr0 === 0.01 && cosLr5 < cosLr0 && cosLr10 < 0.001) {
    console.log('   ✓ Cosine decay correct\n');
    passed++;
} else {
    console.log('   ✗ Cosine decay wrong\n');
    failed++;
}

// Summary
console.log('═══════════════════════════════════════════════════════════');
console.log(`  Results: ${passed} passed, ${failed} failed`);
console.log('═══════════════════════════════════════════════════════════\n');

if (failed > 0) process.exit(1);
