import { totalmem, cpus } from 'os';
import { existsSync } from 'fs';
import { CHROME_PATHS, VALID_BACKENDS, VALID_POWER_PREFS, MAX_MEMORY_MB, DEFAULT_MEMORY_MB, LAYER_TYPES, OPTIMIZERS } from './constants.js';

export const isBun = typeof Bun !== 'undefined';

export function getSystemInfo() {
    const cpuInfo = cpus();
    return {
        runtime: isBun ? 'bun' : 'node',
        version: isBun ? Bun.version : process.version,
        memory: Math.floor(totalmem() / (1024 * 1024)),
        cpus: cpuInfo.length,
        cpuModel: cpuInfo[0]?.model?.trim() || 'unknown',
        platform: process.platform,
        arch: process.arch
    };
}

export function getCpuCount() {
    return cpus().length;
}

export function getSystemMemory() {
    return Math.floor(totalmem() / (1024 * 1024));
}

export function getEffectiveMemory(memoryOption) {
    if (memoryOption === 'auto' || memoryOption === undefined) {
        return DEFAULT_MEMORY_MB;
    }
    if (typeof memoryOption === 'number') {
        return Math.min(memoryOption, MAX_MEMORY_MB);
    }
    return DEFAULT_MEMORY_MB;
}

export function getEffectiveThreads(threadsOption) {
    const cpuCount = getCpuCount();
    if (threadsOption === 'auto' || threadsOption === undefined) {
        return cpuCount;
    }
    if (typeof threadsOption === 'number' && threadsOption > 0) {
        return threadsOption;
    }
    return cpuCount;
}

export function findChrome(customPath, logger = null) {
    if (customPath && existsSync(customPath)) return customPath;

    const found = CHROME_PATHS.find(p => existsSync(p));

    if (!found && logger) {
        logger.debug('System Chrome not found, using Puppeteer bundled Chromium');
    }

    return found || null;
}

export function validateOptions(options, cpuCount, logger) {
    const errors = [];

    if (!VALID_BACKENDS.includes(options.backend)) {
        errors.push(`Invalid backend '${options.backend}'. Valid: ${VALID_BACKENDS.join(', ')}`);
    }

    if (!VALID_POWER_PREFS.includes(options.powerPreference)) {
        errors.push(`Invalid powerPreference '${options.powerPreference}'. Valid: ${VALID_POWER_PREFS.join(', ')}`);
    }

    if (options.port < 1 || options.port > 65535) {
        errors.push(`Invalid port ${options.port}. Must be 1-65535`);
    }

    if (errors.length > 0) {
        throw new Error(errors.join('; '));
    }

    const effectiveThreads = getEffectiveThreads(options.threads);
    if (effectiveThreads > cpuCount) {
        logger.warn(`threads (${effectiveThreads}) exceeds available cores (${cpuCount})`);
    }

    if (options.timeout < 1000) {
        logger.warn(`timeout (${options.timeout}ms) is very low`);
    }

    const effectiveMemory = getEffectiveMemory(options.memory);
    if (effectiveMemory >= MAX_MEMORY_MB) {
        logger.debug(`Memory capped at ${MAX_MEMORY_MB}MB`);
    }
}

export function validateTrainConfig(config) {
    const errors = [];

    if (!config.layers || !Array.isArray(config.layers) || config.layers.length === 0) {
        errors.push('config.layers is required and must be a non-empty array');
    } else {
        for (let i = 0; i < config.layers.length; i++) {
            const layer = config.layers[i];
            if (!layer.type) {
                errors.push(`Layer ${i}: missing 'type' property`);
            } else if (!LAYER_TYPES.includes(layer.type)) {
                errors.push(`Layer ${i}: unknown type '${layer.type}'. Valid: ${LAYER_TYPES.join(', ')}`);
            }

            if (i === 0 && layer.type === 'dense' && !layer.inputShape) {
                errors.push(`Layer 0: first dense layer requires 'inputShape'`);
            }
        }
    }

    if (!config.data) {
        errors.push('config.data is required');
    } else {
        if (config.data.xs && config.data.ys) {
            // Custom data provided
        } else {
            if (!config.data.samples || config.data.samples < 1) {
                errors.push('config.data.samples must be a positive number');
            }
            if (!config.data.features || config.data.features < 1) {
                errors.push('config.data.features must be a positive number');
            }
        }

        if (config.layers && config.layers.length > 0) {
            const firstLayer = config.layers[0];
            if (firstLayer.inputShape && config.data.features) {
                const expectedFeatures = Array.isArray(firstLayer.inputShape)
                    ? firstLayer.inputShape[0]
                    : firstLayer.inputShape;
                if (expectedFeatures !== config.data.features) {
                    errors.push(`inputShape mismatch: layer expects ${expectedFeatures} features, data has ${config.data.features}`);
                }
            }
        }
    }

    if (config.compile) {
        const optimizer = config.compile.optimizer;
        if (optimizer) {
            // Support both string and object format
            if (typeof optimizer === 'string') {
                if (!OPTIMIZERS.includes(optimizer)) {
                    errors.push(`Unknown optimizer '${optimizer}'. Valid: ${OPTIMIZERS.join(', ')}`);
                }
            } else if (typeof optimizer === 'object') {
                const type = optimizer.type || 'adam';
                if (!OPTIMIZERS.includes(type)) {
                    errors.push(`Unknown optimizer type '${type}'. Valid: ${OPTIMIZERS.join(', ')}`);
                }
            }
        }
    }

    if (config.fit) {
        if (config.fit.epochs && (config.fit.epochs < 1 || !Number.isInteger(config.fit.epochs))) {
            errors.push('fit.epochs must be a positive integer');
        }
        if (config.fit.batchSize && (config.fit.batchSize < 1 || !Number.isInteger(config.fit.batchSize))) {
            errors.push('fit.batchSize must be a positive integer');
        }
        if (config.fit.validationSplit !== undefined && (config.fit.validationSplit < 0 || config.fit.validationSplit >= 1)) {
            errors.push('fit.validationSplit must be between 0 and 1');
        }
    }

    if (errors.length > 0) {
        throw new Error(`Training config validation failed:\n  - ${errors.join('\n  - ')}`);
    }
}

export function formatBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
}

export function formatDuration(ms) {
    if (ms < 1000) return ms + 'ms';
    return (ms / 1000).toFixed(2) + 's';
}

export function needsCrossOriginIsolation(backend, threads) {
    return backend === 'wasm' && getEffectiveThreads(threads) > 1;
}
