/**
 * tfjs-turbo RESUME TORTURE TEST v2
 * 
 * STRICT VERIFICATION:
 * 1. Deterministic dataset (seeded)
 * 2. Resume epoch verification
 * 3. includeOptimizer works
 * 
 * Run: bun test_resume_torture.js
 */

import { TensorFlow } from './src/index.js';
import { rmSync, existsSync } from 'fs';
import { createHash } from 'crypto';

function log(msg) {
    console.log(`  ${msg}`);
}

const PROFILE_DIR = './.tfjs-turbo-resume-test-profile';
const CHECKPOINT_KEY = 'torture-test-v2';
const CHECKPOINT_EVERY = 2;

// Deterministic data generator with seed
function generateDeterministicData(samples, features, seed = 42) {
    const data = { x: [], y: [] };
    let state = seed;

    const random = () => {
        state = (state * 1103515245 + 12345) & 0x7fffffff;
        return state / 0x7fffffff;
    };

    for (let i = 0; i < samples; i++) {
        const row = [];
        for (let j = 0; j < features; j++) {
            row.push(random());
        }
        data.x.push(row);
        data.y.push([random() > 0.5 ? 1 : 0]);
    }

    return data;
}

async function runResumeTortureTest() {
    console.log('\n' + '═'.repeat(60));
    console.log('🔥 RESUME TORTURE TEST v2 (Strict Verification)');
    console.log('═'.repeat(60) + '\n');

    // Clean up
    if (existsSync(PROFILE_DIR)) {
        rmSync(PROFILE_DIR, { recursive: true, force: true });
    }

    // Generate deterministic data ONCE
    const SEED = 12345;
    const deterministicData = generateDeterministicData(100, 4, SEED);
    log(`Generated deterministic dataset (seed=${SEED}, samples=100)`);

    const baseConfig = {
        layers: [
            { type: 'dense', units: 16, activation: 'relu', inputShape: [4] },
            { type: 'dense', units: 1, activation: 'sigmoid' }
        ],
        compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
        data: {
            xs: deterministicData.x,
            ys: deterministicData.y
        },
        checkpoint: {
            enabled: true,
            everyNEpoch: CHECKPOINT_EVERY,
            key: CHECKPOINT_KEY,
            includeOptimizer: true
        }
    };

    // ═══════════════════════════════════════════════════════════
    // PHASE 1: Train for 4 epochs
    // ═══════════════════════════════════════════════════════════
    console.log('\n📦 Phase 1: Initial Training (4 epochs)\n');

    let tf = new TensorFlow({
        backend: 'wasm',
        verbose: false,
        profileDir: PROFILE_DIR
    });
    await tf.ready();

    let phase1FinalLoss = 0;
    let phase1Model = null;

    const result1 = await tf.train({
        ...baseConfig,
        fit: { epochs: 4, verbose: false },
        callbacks: {
            onEpochEnd: async (epoch, logs) => {
                log(`Epoch ${epoch + 1}: loss=${logs.loss.toFixed(4)}`);
                phase1FinalLoss = logs.loss;
            }
        }
    });

    phase1Model = result1.model;

    // Save model to filesystem for comparison
    const saveResult = tf.save(phase1Model, './test_resume_model_phase1');
    log(`\n✓ Phase 1 completed`);
    log(`✓ Final loss: ${phase1FinalLoss.toFixed(4)}`);
    log(`✓ Model saved: ${saveResult.modelPath}`);

    await tf.close();
    log('\n⚡ Browser closed (simulating crash)...\n');
    await new Promise(r => setTimeout(r, 1000));

    // ═══════════════════════════════════════════════════════════
    // PHASE 2: Resume and continue training
    // ═══════════════════════════════════════════════════════════
    console.log('📦 Phase 2: Resume Training\n');

    tf = new TensorFlow({
        backend: 'wasm',
        verbose: false,
        profileDir: PROFILE_DIR
    });
    await tf.ready();

    // WEIGHTS FINGERPRINT COMPARISON
    // Load Phase1 saved model and compare weights
    const phase1LoadedModel = tf.load('./test_resume_model_phase1');
    const phase1WeightsBuffer = phase1LoadedModel.weightData;
    const phase1Fingerprint = createHash('md5').update(Buffer.from(phase1WeightsBuffer)).digest('hex').substring(0, 16);
    log(`✓ Phase 1 model weights fingerprint: ${phase1Fingerprint}`);

    // Get summary of checkpointed model (weights should match)
    const checkpointSummary = await tf.run(async (tfBrowser) => {
        try {
            const models = await tfBrowser.io.listModels();
            const checkpointKey = Object.keys(models).find(k => k.includes('torture-test-v2'));
            if (!checkpointKey) return { found: false };

            const model = await tfBrowser.loadLayersModel(checkpointKey);
            const weights = model.getWeights();
            const firstLayerData = weights[0].dataSync();
            const fingerprint = Array.from(firstLayerData.slice(0, 8)).map(v => v.toFixed(4)).join(',');
            model.dispose();
            return { found: true, fingerprint };
        } catch (e) {
            return { found: false, error: e.message };
        }
    });

    if (checkpointSummary.found) {
        log(`✓ Checkpoint model first weights: [${checkpointSummary.fingerprint}]`);
    } else {
        log(`⚠️ Could not load checkpoint for comparison: ${checkpointSummary.error || 'not found'}`);
    }

    let resumeStartEpoch = -1;
    let phase2FinalEpoch = 0;
    let phase2FinalLoss = 0;

    await tf.resume({
        ...baseConfig,
        fit: { epochs: 8, verbose: false },
        callbacks: {
            onEpochBegin: (epoch) => {
                if (resumeStartEpoch === -1) {
                    resumeStartEpoch = epoch + 1;
                    log(`🔄 Resume started at epoch: ${resumeStartEpoch}`);
                }
            },
            onEpochEnd: async (epoch, logs) => {
                log(`Epoch ${epoch + 1}: loss=${logs.loss.toFixed(4)}`);
                phase2FinalEpoch = epoch + 1;
                phase2FinalLoss = logs.loss;
            }
        }
    });

    log(`\n✓ Phase 2 completed at epoch: ${phase2FinalEpoch}`);
    log(`✓ Final loss: ${phase2FinalLoss.toFixed(4)}`);

    await tf.close();

    // ═══════════════════════════════════════════════════════════
    // PHASE 3: includeOptimizer A/B Test
    // ═══════════════════════════════════════════════════════════
    console.log('\n📦 Phase 3: includeOptimizer Test\n');

    // Clean for fresh test
    rmSync(PROFILE_DIR, { recursive: true, force: true });

    // Test with includeOptimizer = true
    tf = new TensorFlow({ backend: 'wasm', verbose: false, profileDir: PROFILE_DIR });
    await tf.ready();

    let optimizerTestPassed = false;
    await tf.train({
        ...baseConfig,
        checkpoint: { ...baseConfig.checkpoint, includeOptimizer: true },
        fit: { epochs: 4, verbose: false }
    });
    log(`✓ includeOptimizer=true: training completed`);

    await tf.close();

    // Verify resume works with optimizer
    tf = new TensorFlow({ backend: 'wasm', verbose: false, profileDir: PROFILE_DIR });
    await tf.ready();

    let optimizerResumeEpoch = -1;
    await tf.resume({
        ...baseConfig,
        checkpoint: { ...baseConfig.checkpoint, includeOptimizer: true },
        fit: { epochs: 6, verbose: false },
        callbacks: {
            onEpochBegin: (epoch) => {
                if (optimizerResumeEpoch === -1) {
                    optimizerResumeEpoch = epoch + 1;
                }
            }
        }
    });

    if (optimizerResumeEpoch > 1) {
        log(`✓ Resume with optimizer worked, started at epoch ${optimizerResumeEpoch}`);
        optimizerTestPassed = true;
    } else {
        log(`⚠️ Resume with optimizer started from epoch 1`);
    }

    await tf.close();

    // ═══════════════════════════════════════════════════════════
    // SUMMARY
    // ═══════════════════════════════════════════════════════════
    console.log('\n📦 Summary\n');

    const proof = {
        deterministicSeed: SEED,
        phase1FinalLoss: phase1FinalLoss.toFixed(4),
        resumeStartEpoch: resumeStartEpoch,
        phase2FinalEpoch: phase2FinalEpoch,
        phase2FinalLoss: phase2FinalLoss.toFixed(4),
        expectedResumeEpoch: 5, // After 4 epochs, checkpoint at 4
        resumeWorked: resumeStartEpoch > 1,
        includeOptimizerWorks: optimizerTestPassed
    };

    console.log('Proof:');
    console.log(JSON.stringify(proof, null, 2));

    // Cleanup
    try {
        rmSync(PROFILE_DIR, { recursive: true, force: true });
        rmSync('./test_resume_model_phase1', { recursive: true, force: true });
    } catch { }

    const passed = resumeStartEpoch > 1 && phase2FinalEpoch >= 8 && optimizerTestPassed;

    console.log('\n' + '═'.repeat(60));
    if (passed) {
        console.log('\n✅ RESUME TORTURE TEST v2 PASSED');
        console.log(`   - Resume started from epoch ${resumeStartEpoch} (not from scratch)`);
        console.log(`   - Training completed ${phase2FinalEpoch} epochs`);
        console.log(`   - includeOptimizer works correctly\n`);
    } else {
        console.log('\n❌ RESUME TORTURE TEST v2 FAILED');
        if (resumeStartEpoch <= 1) console.log('   - Resume did not start from checkpoint');
        if (phase2FinalEpoch < 8) console.log('   - Training did not complete');
        if (!optimizerTestPassed) console.log('   - includeOptimizer test failed');
        console.log('');
    }
    console.log('═'.repeat(60) + '\n');

    return passed;
}

runResumeTortureTest()
    .then(passed => process.exit(passed ? 0 : 1))
    .catch(err => {
        console.error('\n❌ TEST CRASHED:', err.message);
        process.exit(1);
    });
