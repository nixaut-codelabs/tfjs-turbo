import chalk from 'chalk';
import {
    TensorFlow,
    Logger,
    Profiler,
    getSystemInfo,
    formatBytes,
    formatDuration,
    normalize,
    trainTestSplit,
    oneHotEncode,
    accuracy,
    createEarlyStopping,
    createLearningRateScheduler,
    VALID_BACKENDS
} from './src/index.js';

async function runTypeScriptTests() {
    console.log('\n' + chalk.bgMagenta.white.bold(' tfjs-turbo TypeScript Maximum Test ') + '\n');

    const sysInfo = getSystemInfo();
    console.log(chalk.gray('  Runtime:'), sysInfo.runtime, sysInfo.version);
    console.log(chalk.gray('  CPU:'), sysInfo.cpuModel);
    console.log('');

    let passed = 0;
    let failed = 0;

    const test = async (name: string, fn: () => Promise<void>) => {
        try {
            const start = performance.now();
            await fn();
            const duration = performance.now() - start;
            console.log(chalk.green('  ✓'), name, chalk.gray(`(${duration.toFixed(1)}ms)`));
            passed++;
        } catch (e: any) {
            console.log(chalk.red('  ✗'), name + ':', e.message);
            failed++;
        }
    };

    console.log(chalk.cyan.bold('━━━ Type Safety Tests ━━━\n'));

    await test('TensorFlow class types', async () => {
        const tf = new TensorFlow({ backend: 'wasm' });
        const opts = tf.getOptions();
        if (opts.backend !== 'wasm') throw new Error('Type mismatch');
    });

    await test('getSystemInfo() return type', async () => {
        const info = getSystemInfo();
        const runtime: string = info.runtime;
        const cpus: number = info.cpus;
        if (!runtime || !cpus) throw new Error('Missing properties');
    });

    await test('normalize() return type', async () => {
        const data: number[][] = [[1, 2], [3, 4]];
        const result = normalize(data);
        if (!Array.isArray(result)) throw new Error('Not an array');
    });

    await test('trainTestSplit() generic type', async () => {
        const x: number[] = [1, 2, 3, 4, 5];
        const y: number[] = [0, 0, 1, 1, 1];
        const split = trainTestSplit(x, y, { testSize: 0.2 });
        const train: number[] = split.xTrain;
        if (!Array.isArray(train)) throw new Error('Type mismatch');
    });

    await test('oneHotEncode() return type', async () => {
        const labels: number[] = [0, 1, 2];
        const encoded: number[][] = oneHotEncode(labels, 3);
        if (encoded[0][0] !== 1) throw new Error('Encoding wrong');
    });

    await test('accuracy() parameter types', async () => {
        const preds: number[][] = [[0.9, 0.1], [0.1, 0.9]];
        const labels: number[][] = [[1, 0], [0, 1]];
        const acc: number = accuracy(preds, labels);
        if (acc !== 1) throw new Error('Accuracy wrong');
    });

    await test('createEarlyStopping() options type', async () => {
        const es = createEarlyStopping({ patience: 5, monitor: 'val_loss' });
        const state = es.getState();
        if (typeof state.wait !== 'number') throw new Error('State type wrong');
    });

    await test('createLearningRateScheduler() return type', async () => {
        const scheduler = createLearningRateScheduler({ schedule: 'step', initialLR: 0.01 });
        const lr: number = scheduler(10);
        if (typeof lr !== 'number') throw new Error('LR type wrong');
    });

    await test('Logger class methods', async () => {
        const logger = new Logger(false, false);
        logger.setVerbose(true);
        logger.setDebug(true);
    });

    await test('Profiler class methods', async () => {
        const profiler = new Profiler();
        profiler.start('test');
        const entry = profiler.end('test');
        if (entry && typeof entry.duration !== 'number') throw new Error('Entry type wrong');
    });

    await test('VALID_BACKENDS constant', async () => {
        const backends: readonly string[] = VALID_BACKENDS;
        if (!backends.includes('wasm')) throw new Error('Missing wasm');
    });

    console.log(chalk.cyan.bold('\n━━━ Integration Tests ━━━\n'));

    const tf = new TensorFlow({
        backend: 'wasm',
        version: 'latest',
        verbose: true,
        simd: true
    });

    await test('TensorFlow ready()', async () => {
        await tf.ready();
        if (!tf.isReady()) throw new Error('Not ready');
    });

    await test('TensorFlow warmup()', async () => {
        const result = await tf.warmup(3);
        if (result.time <= 0) throw new Error('Invalid warmup time');
    });

    await test('TensorFlow train()', async () => {
        const result = await tf.train({
            layers: [
                { type: 'dense', units: 16, activation: 'relu', inputShape: [5] },
                { type: 'dense', units: 1, activation: 'sigmoid' }
            ],
            compile: { optimizer: 'adam', loss: 'binaryCrossentropy' },
            data: { samples: 100, features: 5, type: 'binary' },
            fit: { epochs: 3, verbose: true }
        }) as { model: any; history: any };

        if (!result.model) throw new Error('No model');
        if (!result.history) throw new Error('No history');

        tf.save(result.model, './ts_max_test_model');
    });

    await test('TensorFlow load() and predict()', async () => {
        const model = await tf.load('./ts_max_test_model');
        const predictions = await tf.predict(model, [
            [1, 2, 3, 4, 5],
            [0.5, 0.5, 0.5, 0.5, 0.5]
        ]);
        if (predictions.length !== 2) throw new Error('Wrong predictions length');
    });

    await test('TensorFlow summary()', async () => {
        const model = await tf.load('./ts_max_test_model');
        const summary = await tf.summary(model) as { totalParams: number };
        if (summary.totalParams <= 0) throw new Error('No params');
    });

    await test('TensorFlow evaluate()', async () => {
        const model = await tf.load('./ts_max_test_model');
        const xTest = Array.from({ length: 20 }, () => [1, 2, 3, 4, 5]);
        const yTest = Array.from({ length: 20 }, () => [1]);
        const metrics = await tf.evaluate(model, xTest, yTest);
        if (typeof metrics.loss !== 'number') throw new Error('No loss');
    });

    await test('TensorFlow run()', async () => {
        const result = await tf.run(async (tf: any) => {
            const a = tf.tensor([1, 2, 3]);
            const data = await a.array();
            a.dispose();
            return data;
        });
        if (result.length !== 3) throw new Error('Wrong result');
    });

    await test('TensorFlow getInfo()', async () => {
        const info = await tf.getInfo();
        if (!info.backend || !info.version) throw new Error('Missing info');
    });

    await test('TensorFlow getProfile()', async () => {
        const profile = tf.getProfile();
        if (!profile.entries || !profile.summary) throw new Error('Missing profile data');
    });

    await test('TensorFlow disposeAll()', async () => {
        await tf.disposeAll();
    });

    await test('TensorFlow close()', async () => {
        await tf.close();
        if (tf.isReady()) throw new Error('Should not be ready');
    });

    console.log('');
    console.log(chalk.gray('─'.repeat(50)));
    console.log('');
    console.log(chalk.bold('Results:'), chalk.green(`${passed} passed`), '/', chalk.red(`${failed} failed`));
    console.log('');

    if (failed > 0) {
        console.log(chalk.red.bold('❌ TypeScript tests failed!'));
        process.exit(1);
    } else {
        console.log(chalk.green.bold('✅ All TypeScript tests passed!'));
    }
}

runTypeScriptTests().catch(err => {
    console.error(chalk.red.bold('Test crashed:'), err.message);
    process.exit(1);
});
