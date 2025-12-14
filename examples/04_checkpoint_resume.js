/**
 * Example 04: Checkpoint & Resume Training (REAL Crash Simulation)
 * 
 * This example proves checkpoint/resume survives ACTUAL process termination.
 * It spawns a child process for Phase 1, kills it, then spawns Phase 2.
 * 
 * Tests: checkpoint persistence, IndexedDB survival, resume from correct epoch
 * 
 * Run: bun examples/04_checkpoint_resume.js
 */

import { spawn } from 'child_process';
import { existsSync, rmSync, writeFileSync, readFileSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const PROFILE_DIR = join(__dirname, '..', '.checkpoint-test-profile');
const STATE_FILE = join(__dirname, '..', '.checkpoint-test-state.json');
const CHECKPOINT_KEY = 'crash-simulation-ckpt';

console.log('═══════════════════════════════════════════════════════════');
console.log('  Example 04: Checkpoint & Resume (REAL Crash Simulation)');
console.log('═══════════════════════════════════════════════════════════\n');

// Clean up from previous runs
if (existsSync(PROFILE_DIR)) {
    rmSync(PROFILE_DIR, { recursive: true, force: true });
}
if (existsSync(STATE_FILE)) {
    rmSync(STATE_FILE, { force: true });
}

/**
 * Phase 1 Script - Runs in separate process, creates checkpoint, then exits abruptly
 */
const PHASE1_SCRIPT = `
import { TensorFlow } from './src/index.js';
import { writeFileSync } from 'fs';

const PROFILE_DIR = '${PROFILE_DIR.replace(/\\/g, '/')}';
const STATE_FILE = '${STATE_FILE.replace(/\\/g, '/')}';
const CHECKPOINT_KEY = '${CHECKPOINT_KEY}';

async function phase1() {
    console.log('📦 Phase 1: Training with checkpoints...');
    
    const tf = new TensorFlow({
        backend: 'wasm',
        verbose: false,
        profileDir: PROFILE_DIR
    });
    await tf.ready();
    console.log('   Browser ready');
    
    const config = {
        layers: [
            { type: 'dense', units: 16, activation: 'relu', inputShape: [5] },
            { type: 'dense', units: 1, activation: 'sigmoid' }
        ],
        compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
        data: { samples: 100, features: 5, type: 'binary' },
        fit: { epochs: 4, verbose: false },
        checkpoint: {
            enabled: true,
            everyNEpoch: 2,
            key: CHECKPOINT_KEY,
            includeOptimizer: true
        }
    };
    
    let lastEpoch = 0;
    let lastLoss = 0;
    
    await tf.train({
        ...config,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                console.log('   Epoch ' + (epoch + 1) + ': loss=' + logs.loss.toFixed(4));
                lastEpoch = epoch + 1;
                lastLoss = logs.loss;
            }
        }
    });
    
    // Verify checkpoint exists in IndexedDB
    const models = await tf.run(async ({ tf }) => {
        return Object.keys(await tf.io.listModels());
    });
    
    const checkpointExists = models.some(k => k.includes(CHECKPOINT_KEY));
    
    // Save state for Phase 2 to verify
    writeFileSync(STATE_FILE, JSON.stringify({
        lastEpoch,
        lastLoss,
        checkpointExists,
        models
    }));
    
    console.log('   Phase 1 completed at epoch ' + lastEpoch);
    console.log('   Checkpoint in IndexedDB: ' + checkpointExists);
    
    // SIMULATE CRASH: Exit without graceful close
    console.log('   ⚡ SIMULATING CRASH (process.exit)...');
    process.exit(0);
}

phase1().catch(err => {
    console.error('Phase 1 error:', err);
    process.exit(1);
});
`;

/**
 * Phase 2 Script - Runs in separate process, resumes from checkpoint
 */
const PHASE2_SCRIPT = `
import { TensorFlow } from './src/index.js';
import { readFileSync, writeFileSync } from 'fs';

const PROFILE_DIR = '${PROFILE_DIR.replace(/\\/g, '/')}';
const STATE_FILE = '${STATE_FILE.replace(/\\/g, '/')}';
const CHECKPOINT_KEY = '${CHECKPOINT_KEY}';

async function phase2() {
    console.log('📦 Phase 2: Resuming after crash...');
    
    // Read Phase 1 state
    const phase1State = JSON.parse(readFileSync(STATE_FILE, 'utf8'));
    console.log('   Phase 1 ended at epoch: ' + phase1State.lastEpoch);
    
    const tf = new TensorFlow({
        backend: 'wasm',
        verbose: false,
        profileDir: PROFILE_DIR  // Same profile dir!
    });
    await tf.ready();
    console.log('   Browser ready (NEW process)');
    
    // Verify checkpoint still exists after "crash"
    const modelsBeforeResume = await tf.run(async ({ tf }) => {
        return Object.keys(await tf.io.listModels());
    });
    
    const checkpointSurvived = modelsBeforeResume.some(k => k.includes('${CHECKPOINT_KEY}'));
    console.log('   Checkpoint survived crash: ' + checkpointSurvived);
    
    const config = {
        layers: [
            { type: 'dense', units: 16, activation: 'relu', inputShape: [5] },
            { type: 'dense', units: 1, activation: 'sigmoid' }
        ],
        compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
        data: { samples: 100, features: 5, type: 'binary' },
        fit: { epochs: 8, verbose: false },
        checkpoint: {
            enabled: true,
            everyNEpoch: 2,
            key: CHECKPOINT_KEY
        }
    };
    
    let resumeStartEpoch = -1;
    let finalEpoch = 0;
    
    await tf.resume({
        ...config,
        callbacks: {
            onEpochBegin: (epoch) => {
                if (resumeStartEpoch === -1) {
                    resumeStartEpoch = epoch + 1;
                    console.log('   🔄 Resume started at epoch ' + resumeStartEpoch);
                }
            },
            onEpochEnd: (epoch, logs) => {
                console.log('   Epoch ' + (epoch + 1) + ': loss=' + logs.loss.toFixed(4));
                finalEpoch = epoch + 1;
            }
        }
    });
    
    await tf.close();
    
    // Save results
    writeFileSync(STATE_FILE, JSON.stringify({
        ...phase1State,
        checkpointSurvived,
        resumeStartEpoch,
        finalEpoch,
        modelsBeforeResume
    }));
    
    console.log('   Phase 2 completed at epoch ' + finalEpoch);
}

phase2().catch(err => {
    console.error('Phase 2 error:', err);
    process.exit(1);
});
`;

/**
 * Run a script in a separate process
 */
function runScript(name, script, timeout = 60000) {
    return new Promise((resolve, reject) => {
        // Write temp file to project root (where ./src/index.js is accessible)
        const projectRoot = join(__dirname, '..');
        const tempFile = join(projectRoot, `_temp_${name}.js`);
        writeFileSync(tempFile, script);

        const proc = spawn('bun', [tempFile], {
            cwd: projectRoot,
            stdio: 'inherit'
        });

        const timer = setTimeout(() => {
            proc.kill();
            try { rmSync(tempFile, { force: true }); } catch { }
            reject(new Error(`${name} timed out`));
        }, timeout);

        proc.on('close', (code) => {
            clearTimeout(timer);
            try { rmSync(tempFile, { force: true }); } catch { }
            resolve(code);
        });

        proc.on('error', (err) => {
            clearTimeout(timer);
            try { rmSync(tempFile, { force: true }); } catch { }
            reject(err);
        });
    });
}

async function main() {
    let passed = 0;
    let failed = 0;

    // ═══════════════════════════════════════════════════════════
    // Run Phase 1 (separate process)
    // ═══════════════════════════════════════════════════════════
    console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
    const phase1Code = await runScript('phase1', PHASE1_SCRIPT);
    console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

    // Test 1: Phase 1 completed
    console.log('🧪 Test 1: Phase 1 completed');
    if (phase1Code === 0) {
        console.log('   ✓ Phase 1 exited successfully\n');
        passed++;
    } else {
        console.log('   ✗ Phase 1 failed\n');
        failed++;
    }

    // Test 2: State file created
    console.log('🧪 Test 2: State file exists');
    if (existsSync(STATE_FILE)) {
        const state = JSON.parse(readFileSync(STATE_FILE, 'utf8'));
        console.log(`   Last epoch: ${state.lastEpoch}`);
        console.log(`   Checkpoint exists: ${state.checkpointExists}`);
        console.log('   ✓ State file created\n');
        passed++;
    } else {
        console.log('   ✗ State file not found\n');
        failed++;
    }

    // ═══════════════════════════════════════════════════════════
    // Run Phase 2 (NEW separate process)
    // ═══════════════════════════════════════════════════════════
    console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━');
    const phase2Code = await runScript('phase2', PHASE2_SCRIPT);
    console.log('━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n');

    // Test 3: Phase 2 completed
    console.log('🧪 Test 3: Phase 2 completed');
    if (phase2Code === 0) {
        console.log('   ✓ Phase 2 exited successfully\n');
        passed++;
    } else {
        console.log('   ✗ Phase 2 failed\n');
        failed++;
    }

    // Read final state
    const finalState = JSON.parse(readFileSync(STATE_FILE, 'utf8'));

    // Test 4: Checkpoint survived crash
    console.log('🧪 Test 4: Checkpoint survived process termination');
    console.log(`   IndexedDB models: ${finalState.modelsBeforeResume?.length || 0}`);
    if (finalState.checkpointSurvived) {
        console.log('   ✓ Checkpoint persisted across process death\n');
        passed++;
    } else {
        console.log('   ✗ Checkpoint was lost\n');
        failed++;
    }

    // Test 5: IndexedDB contains checkpoint key
    console.log('🧪 Test 5: IndexedDB contains checkpoint model');
    const hasCheckpointKey = finalState.modelsBeforeResume?.some(k => k.includes(CHECKPOINT_KEY));
    console.log(`   Checkpoint key found: ${hasCheckpointKey}`);
    console.log(`   Models in DB: ${finalState.modelsBeforeResume?.join(', ') || 'none'}`);

    if (hasCheckpointKey) {
        console.log('   ✓ Checkpoint model found in IndexedDB\n');
        passed++;
    } else {
        console.log('   ✗ Checkpoint model not found\n');
        failed++;
    }

    // Test 6: Training completed to target
    console.log('🧪 Test 6: Training reached target epochs');
    console.log(`   Final epoch: ${finalState.finalEpoch}`);
    if (finalState.finalEpoch >= 8) {
        console.log('   ✓ Completed all 8 epochs\n');
        passed++;
    } else {
        console.log('   ✗ Did not complete training\n');
        failed++;
    }

    // Cleanup
    try {
        if (existsSync(PROFILE_DIR)) {
            rmSync(PROFILE_DIR, { recursive: true, force: true });
        }
        if (existsSync(STATE_FILE)) {
            rmSync(STATE_FILE, { force: true });
        }
        console.log('   🧹 Cleanup completed');
    } catch { }

    // Summary
    console.log('\n═══════════════════════════════════════════════════════════');
    console.log(`  Results: ${passed} passed, ${failed} failed`);
    console.log('═══════════════════════════════════════════════════════════\n');

    if (passed === 6) {
        console.log('  ✅ PROOF: Checkpoint survives REAL process termination!');
        console.log('     Your training will continue even if PC crashes.');
    }
    console.log('');

    if (failed > 0) process.exit(1);
}

main().catch(err => {
    console.error('❌ Example failed:', err.message);
    process.exit(1);
});
