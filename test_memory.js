import chalk from 'chalk';
import { TensorFlow, formatBytes } from './src/index.js';

console.log(chalk.bgMagenta.white.bold('\n Memory Leak Detector Test \n'));

async function testMemoryLeakDetector() {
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

    const tf = new TensorFlow({
        backend: 'wasm',
        verbose: true,
        memoryLeakThreshold: 50
    });

    await tf.ready();

    console.log(chalk.cyan.bold('\n━━━ Memory Tracking ━━━\n'));

    await test('trackMemory() initial', async () => {
        const entry = await tf.trackMemory('initial');
        console.log(chalk.gray(`    → Tensors: ${entry.numTensors}, Bytes: ${formatBytes(entry.numBytes)}`));
        if (entry.numTensors === undefined) throw new Error('No tensor count');
    });

    await test('trackMemory() after operations', async () => {
        await tf.run(async ({ tf }) => {
            const a = tf.randomNormal([1000, 1000]);
            const b = tf.randomNormal([1000, 1000]);
            const c = tf.matMul(a, b);
            await c.data();
        });

        const entry = await tf.trackMemory('after-ops');
        console.log(chalk.gray(`    → Tensors: ${entry.numTensors}, Delta: ${entry.deltaMB?.toFixed(2) || 0}MB`));
    });

    await test('trackMemory() after more operations', async () => {
        for (let i = 0; i < 5; i++) {
            await tf.run(async ({ tf }) => {
                const x = tf.randomNormal([500, 500]);
                const y = tf.matMul(x, x.transpose());
                await y.data();
            });
            await tf.trackMemory(`iteration-${i}`);
        }
    });

    console.log(chalk.cyan.bold('\n━━━ Memory Report ━━━\n'));

    await test('getMemoryReport() returns summary', async () => {
        const report = tf.getMemoryReport();

        console.log(chalk.gray(`    → Entries: ${report.summary.entries}`));
        console.log(chalk.gray(`    → Total Growth: ${report.summary.totalGrowthMB.toFixed(2)}MB`));
        console.log(chalk.gray(`    → Avg Delta: ${report.summary.avgDeltaMB.toFixed(2)}MB`));
        console.log(chalk.gray(`    → Max Delta: ${report.summary.maxDeltaMB.toFixed(2)}MB`));
        console.log(chalk.gray(`    → Leak Suspected: ${report.summary.leakSuspected}`));

        if (!report.summary) throw new Error('No summary');
    });

    await test('checkMemoryLeak() returns verdict', async () => {
        const result = await tf.checkMemoryLeak();

        console.log(chalk.gray(`    → Checked: ${result.checked}`));
        console.log(chalk.gray(`    → Leak Suspected: ${result.leakSuspected}`));
        console.log(chalk.gray(`    → Recommendation: ${result.recommendation}`));

        if (!result.checked) throw new Error('Not checked');
    });

    await test('clearMemoryLog() clears data', async () => {
        tf.clearMemoryLog();
        const report = tf.getMemoryReport();
        if (report.entries.length !== 0) throw new Error('Log not cleared');
    });

    console.log(chalk.cyan.bold('\n━━━ Cleanup ━━━\n'));

    await test('close()', async () => {
        await tf.close();
    });

    console.log('');
    console.log(chalk.gray('─'.repeat(50)));
    console.log('');
    console.log(chalk.bold('Results:'), chalk.green(`${passed} passed`), '/', chalk.red(`${failed} failed`));
    console.log('');

    if (failed > 0) {
        console.log(chalk.red.bold('❌ Memory Leak Detector tests failed!'));
        process.exit(1);
    } else {
        console.log(chalk.green.bold('✅ Memory Leak Detector tests passed!'));
    }
}

testMemoryLeakDetector().catch(err => {
    console.error(chalk.red.bold('Test crashed:'), err.message);
    process.exit(1);
});
