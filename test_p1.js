import chalk from 'chalk';
import { TensorFlow, BucketManager, getSystemInfo, formatDuration } from './src/index.js';

console.log(chalk.bgBlue.white.bold('\n tfjs-turbo P1 Tests: Bucket + Checkpoint + Resume \n'));

const sysInfo = getSystemInfo();
console.log(chalk.gray('  Runtime:'), sysInfo.runtime, sysInfo.version);
console.log('');

async function runP1Tests() {
    let passed = 0;
    let failed = 0;

    const test = async (name, fn) => {
        try {
            const start = performance.now();
            await fn();
            console.log(chalk.green('  ✓'), name, chalk.gray(`(${(performance.now() - start).toFixed(1)}ms)`));
            passed++;
        } catch (e) {
            console.log(chalk.red('  ✗'), name + ':', e.message);
            failed++;
        }
    };

    // === BucketManager Tests ===
    console.log(chalk.cyan.bold('\n━━━ BucketManager: Text Buckets ━━━\n'));

    const bucketMgr = new BucketManager();

    await test('Text bucket: 100 tokens → 256', async () => {
        const result = bucketMgr.selectTextBucket(100);
        if (result.bucket !== 256) throw new Error(`Expected 256, got ${result.bucket}`);
        if (result.padding !== 156) throw new Error(`Expected padding 156, got ${result.padding}`);
    });

    await test('Text bucket: 300 tokens → 512', async () => {
        const result = bucketMgr.selectTextBucket(300);
        if (result.bucket !== 512) throw new Error(`Expected 512, got ${result.bucket}`);
    });

    await test('Text bucket: 1000 tokens → 1024', async () => {
        const result = bucketMgr.selectTextBucket(1000);
        if (result.bucket !== 1024) throw new Error(`Expected 1024, got ${result.bucket}`);
    });

    await test('Text bucket: 5000 tokens → 4096 (truncate)', async () => {
        const result = bucketMgr.selectTextBucket(5000);
        if (result.bucket !== 4096) throw new Error(`Expected 4096, got ${result.bucket}`);
        if (result.truncate !== 904) throw new Error(`Expected truncate 904, got ${result.truncate}`);
    });

    console.log(chalk.cyan.bold('\n━━━ BucketManager: Image Buckets ━━━\n'));

    await test('Image bucket: 200x200 → 224x224', async () => {
        const result = bucketMgr.selectImageBucket(200, 200);
        if (result.bucket[0] !== 224 || result.bucket[1] !== 224) {
            throw new Error(`Expected [224,224], got ${result.bucket}`);
        }
    });

    await test('Image bucket: 300x400 → 512x512', async () => {
        const result = bucketMgr.selectImageBucket(300, 400);
        if (result.bucket[0] !== 512) throw new Error(`Expected 512, got ${result.bucket[0]}`);
    });

    await test('Image bucket: 600x800 → 1024x1024', async () => {
        const result = bucketMgr.selectImageBucket(600, 800);
        if (result.bucket[0] !== 1024) throw new Error(`Expected 1024, got ${result.bucket[0]}`);
    });

    console.log(chalk.cyan.bold('\n━━━ BucketManager: Audio Buckets ━━━\n'));

    await test('Audio bucket: 10000 samples → 16000', async () => {
        const result = bucketMgr.selectAudioBucket(10000);
        if (result.bucket !== 16000) throw new Error(`Expected 16000, got ${result.bucket}`);
    });

    await test('Audio bucket: 50000 samples → 64000', async () => {
        const result = bucketMgr.selectAudioBucket(50000);
        if (result.bucket !== 64000) throw new Error(`Expected 64000, got ${result.bucket}`);
    });

    console.log(chalk.cyan.bold('\n━━━ BucketManager: Cache (LRU) ━━━\n'));

    const cacheMgr = new BucketManager({ maxCachedModels: 3 });

    await test('Cache: set and get', async () => {
        cacheMgr.setInCache('arch1', 256, 'wasm', { name: 'model1' });
        const result = cacheMgr.getFromCache('arch1', 256, 'wasm');
        if (!result || result.name !== 'model1') throw new Error('Cache miss');
    });

    await test('Cache: hit rate tracking', async () => {
        cacheMgr.getFromCache('arch1', 256, 'wasm');
        cacheMgr.getFromCache('arch1', 256, 'wasm');
        cacheMgr.getFromCache('nonexistent', 512, 'wasm');

        const stats = cacheMgr.getStats();
        console.log(chalk.gray(`    → Hits: ${stats.hits}, Misses: ${stats.misses}, Rate: ${stats.hitRate}`));

        if (stats.hits < 3) throw new Error('Expected at least 3 hits');
    });

    await test('Cache: LRU eviction at max capacity', async () => {
        cacheMgr.setInCache('arch2', 512, 'wasm', { name: 'model2' });
        cacheMgr.setInCache('arch3', 1024, 'wasm', { name: 'model3' });
        cacheMgr.setInCache('arch4', 2048, 'wasm', { name: 'model4' });

        const stats = cacheMgr.getStats();
        console.log(chalk.gray(`    → Cache size: ${stats.size}/${stats.maxSize}`));

        if (stats.size > 3) throw new Error('Cache exceeded max size');

        const evicted = cacheMgr.getFromCache('arch1', 256, 'wasm');
        if (evicted) throw new Error('arch1 should have been evicted');
    });

    console.log(chalk.cyan.bold('\n━━━ BucketManager: Utilities ━━━\n'));

    await test('padSequence: pad short sequence', async () => {
        const seq = [1, 2, 3];
        const { padded, mask } = BucketManager.padSequence(seq, 5);

        if (padded.length !== 5) throw new Error('Wrong padded length');
        if (mask.filter(m => m === 1).length !== 3) throw new Error('Wrong mask');
        if (padded[3] !== 0) throw new Error('Padding should be 0');
    });

    await test('truncateSequence: truncate long sequence', async () => {
        const seq = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        const result = BucketManager.truncateSequence(seq, 5);

        if (result.length !== 5) throw new Error('Wrong length');
        if (result[4] !== 5) throw new Error('Wrong last element');
    });

    await test('getResizeDimensions: resize mode', async () => {
        const result = BucketManager.getResizeDimensions(480, 640, [224, 224], 'resize');
        if (result.newHeight !== 224 || result.newWidth !== 224) {
            throw new Error('Wrong resize dimensions');
        }
    });

    await test('getResizeDimensions: letterbox mode', async () => {
        const result = BucketManager.getResizeDimensions(480, 640, [224, 224], 'letterbox');
        console.log(chalk.gray(`    → Letterbox: ${result.newWidth}x${result.newHeight}, pad: top=${result.padTop}, left=${result.padLeft}`));

        if (result.padTop === undefined) throw new Error('Missing padTop');
    });

    // === Resume Correctness Test ===
    console.log(chalk.cyan.bold('\n━━━ Resume Correctness Test ━━━\n'));

    const tf1 = new TensorFlow({
        backend: 'wasm',
        verbose: true,
        protocolTimeout: 0,
        profileDir: './.tfjs-turbo-test-profile'
    });

    await tf1.ready();

    await test('Train 3 epochs with checkpoint', async () => {
        const result = await tf1.train({
            layers: [
                { type: 'dense', units: 8, activation: 'relu', inputShape: [4] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 50, features: 4, type: 'binary' },
            fit: { epochs: 3, verbose: false },
            checkpoint: {
                enabled: true,
                everyNEpoch: 1,
                key: 'resume-test'
            }
        });

        if (result.history.loss.length !== 3) throw new Error('Expected 3 epochs');
        console.log(chalk.gray(`    → Final loss: ${result.history.loss[2].toFixed(4)}`));
    });

    await tf1.close();

    console.log(chalk.gray('    → Closed tf1, simulating crash/restart...'));

    const tf2 = new TensorFlow({
        backend: 'wasm',
        verbose: true,
        protocolTimeout: 0,
        profileDir: './.tfjs-turbo-test-profile'
    });

    await tf2.ready();

    await test('Resume from epoch 3, train to 5', async () => {
        const result = await tf2.resume({
            layers: [
                { type: 'dense', units: 8, activation: 'relu', inputShape: [4] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 50, features: 4, type: 'binary' },
            fit: { epochs: 5, verbose: false },
            checkpoint: {
                enabled: true,
                everyNEpoch: 1,
                key: 'resume-test'
            }
        });

        console.log(chalk.gray(`    → Initial epoch: ${result.initialEpoch}, Final epoch: ${result.finalEpoch}`));

        if (result.initialEpoch < 1) throw new Error('Should have resumed from saved epoch');
    });

    await tf2.close();

    // === Summary ===
    console.log('');
    console.log(chalk.gray('─'.repeat(60)));
    console.log('');
    console.log(chalk.bold('P1 Test Results:'), chalk.green(`${passed} passed`), '/', chalk.red(`${failed} failed`));
    console.log('');

    if (failed > 0) {
        console.log(chalk.red.bold('❌ Some P1 tests failed!'));
        process.exit(1);
    } else {
        console.log(chalk.green.bold('✅ All P1 tests passed!'));
    }
}

runP1Tests().catch(err => {
    console.error(chalk.red.bold('Test crashed:'), err.message);
    console.error(err.stack);
    process.exit(1);
});
