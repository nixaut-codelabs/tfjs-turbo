import chalk from 'chalk';
import { VALID_BACKENDS } from './constants.js';
import { formatDuration, formatBytes } from './utils.js';

export class Benchmark {
    constructor(logger) {
        this._log = logger;
        this._results = [];
    }

    async runAll(browser, options = {}) {
        const {
            backends = ['wasm', 'webgl', 'cpu'],
            sizes = ['small', 'medium', 'large'],
            warmupRuns = 2,
            testRuns = 5,
            onProgress = null
        } = options;

        const configs = {
            small: { samples: 100, features: 10, units: [32, 16], epochs: 5 },
            medium: { samples: 1000, features: 50, units: [128, 64, 32], epochs: 10 },
            large: { samples: 5000, features: 100, units: [256, 128, 64, 32], epochs: 10 }
        };

        const results = [];
        const totalTests = backends.length * sizes.length;
        let currentTest = 0;

        for (const backend of backends) {
            for (const size of sizes) {
                currentTest++;
                const config = configs[size];

                if (onProgress) {
                    onProgress({
                        phase: 'testing',
                        backend,
                        size,
                        current: currentTest,
                        total: totalTests,
                        percent: Math.round((currentTest / totalTests) * 100)
                    });
                }

                try {
                    const result = await this._runSingleBenchmark(
                        browser, backend, config, warmupRuns, testRuns
                    );
                    results.push({ backend, size, ...result, success: true });
                } catch (error) {
                    results.push({ backend, size, success: false, error: error.message });
                }
            }
        }

        this._results = results;
        return this._generateReport(results);
    }

    async _runSingleBenchmark(browser, backend, config, warmupRuns, testRuns) {
        const times = [];

        const benchScript = this._generateBenchScript(config, warmupRuns, testRuns);

        const result = await browser.evaluate(async (backend, benchScript) => {
            try {
                await tf.setBackend(backend);
                await tf.ready();
            } catch (e) {
                return { success: false, error: `Backend ${backend} not available` };
            }

            eval(benchScript);
            return await runBenchmark();
        }, backend, benchScript);

        if (!result.success) {
            throw new Error(result.error);
        }

        return result;
    }

    _generateBenchScript(config, warmupRuns, testRuns) {
        return `
            async function runBenchmark() {
                const config = ${JSON.stringify(config)};
                const warmupRuns = ${warmupRuns};
                const testRuns = ${testRuns};

                const buildModel = () => {
                    const model = tf.sequential();
                    model.add(tf.layers.dense({ 
                        units: config.units[0], 
                        activation: 'relu', 
                        inputShape: [config.features] 
                    }));
                    for (let i = 1; i < config.units.length; i++) {
                        model.add(tf.layers.dense({ units: config.units[i], activation: 'relu' }));
                    }
                    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
                    model.compile({ optimizer: 'adam', loss: 'binaryCrossentropy', metrics: ['accuracy'] });
                    return model;
                };

                const xs = tf.randomNormal([config.samples, config.features]);
                const ys = tf.randomUniform([config.samples, 1]).round();

                // Warmup
                for (let i = 0; i < warmupRuns; i++) {
                    const model = buildModel();
                    await model.fit(xs, ys, { epochs: 1, batchSize: 32, verbose: 0 });
                    model.dispose();
                }

                // Benchmark runs
                const times = [];
                for (let i = 0; i < testRuns; i++) {
                    const model = buildModel();
                    const start = performance.now();
                    await model.fit(xs, ys, { epochs: config.epochs, batchSize: 32, verbose: 0 });
                    const end = performance.now();
                    times.push(end - start);
                    model.dispose();
                }

                xs.dispose();
                ys.dispose();

                const avg = times.reduce((a, b) => a + b, 0) / times.length;
                const min = Math.min(...times);
                const max = Math.max(...times);
                const std = Math.sqrt(times.reduce((sq, n) => sq + Math.pow(n - avg, 2), 0) / times.length);

                return {
                    success: true,
                    times,
                    avg,
                    min,
                    max,
                    std,
                    samplesPerSecond: Math.round((config.samples * config.epochs) / (avg / 1000)),
                    memory: tf.memory()
                };
            }
        `;
    }

    _generateReport(results) {
        const successful = results.filter(r => r.success);
        const failed = results.filter(r => !r.success);

        const byBackend = {};
        for (const r of successful) {
            if (!byBackend[r.backend]) byBackend[r.backend] = [];
            byBackend[r.backend].push(r);
        }

        const rankings = successful
            .filter(r => r.size === 'medium')
            .sort((a, b) => a.avg - b.avg)
            .map((r, i) => ({ rank: i + 1, backend: r.backend, avgTime: r.avg }));

        return {
            results: successful,
            failed,
            byBackend,
            rankings,
            fastest: rankings[0]?.backend || null,
            summary: this._formatSummary(results)
        };
    }

    _formatSummary(results) {
        const lines = [''];
        lines.push(chalk.cyan.bold('━━━ Benchmark Results ━━━'));
        lines.push('');

        const grouped = {};
        for (const r of results) {
            if (!grouped[r.backend]) grouped[r.backend] = {};
            grouped[r.backend][r.size] = r;
        }

        for (const [backend, sizes] of Object.entries(grouped)) {
            lines.push(chalk.bold(`  ${backend.toUpperCase()}`));
            for (const [size, result] of Object.entries(sizes)) {
                if (result.success) {
                    lines.push(`    ${size}: ${formatDuration(result.avg)} (${result.samplesPerSecond} samples/s)`);
                } else {
                    lines.push(chalk.red(`    ${size}: FAILED - ${result.error}`));
                }
            }
            lines.push('');
        }

        return lines.join('\n');
    }

    getResults() {
        return this._results;
    }
}

export default Benchmark;
