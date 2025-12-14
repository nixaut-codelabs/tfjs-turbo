export class Profiler {
    constructor() {
        this._entries = [];
        this._activeTimers = new Map();
    }

    start(label) {
        this._activeTimers.set(label, {
            start: performance.now(),
            memory: process.memoryUsage()
        });
    }

    end(label) {
        const timer = this._activeTimers.get(label);
        if (!timer) return null;

        const endTime = performance.now();
        const endMemory = process.memoryUsage();

        const entry = {
            label,
            duration: endTime - timer.start,
            memoryDelta: {
                heapUsed: endMemory.heapUsed - timer.memory.heapUsed,
                heapTotal: endMemory.heapTotal - timer.memory.heapTotal,
                external: endMemory.external - timer.memory.external
            },
            timestamp: new Date().toISOString()
        };

        this._entries.push(entry);
        this._activeTimers.delete(label);
        return entry;
    }

    async measure(label, fn) {
        this.start(label);
        try {
            const result = await fn();
            return { result, profile: this.end(label) };
        } catch (error) {
            this.end(label);
            throw error;
        }
    }

    getEntries() {
        return [...this._entries];
    }

    getSummary() {
        const summary = {};
        for (const entry of this._entries) {
            if (!summary[entry.label]) {
                summary[entry.label] = { count: 0, totalTime: 0, avgTime: 0 };
            }
            summary[entry.label].count++;
            summary[entry.label].totalTime += entry.duration;
            summary[entry.label].avgTime = summary[entry.label].totalTime / summary[entry.label].count;
        }
        return summary;
    }

    clear() {
        this._entries = [];
        this._activeTimers.clear();
    }
}

export function createProgressCallback(options = {}) {
    const {
        onEpochStart = null,
        onEpochEnd = null,
        onBatchStart = null,
        onBatchEnd = null,
        onTrainStart = null,
        onTrainEnd = null,
        verbose = true
    } = options;

    let trainStartTime = 0;
    let epochStartTime = 0;
    let totalBatches = 0;
    let processedBatches = 0;

    return {
        onTrainBegin: (logs) => {
            trainStartTime = Date.now();
            if (onTrainStart) onTrainStart(logs);
        },
        onTrainEnd: (logs) => {
            const duration = Date.now() - trainStartTime;
            if (onTrainEnd) onTrainEnd({ ...logs, duration });
        },
        onEpochBegin: (epoch, logs) => {
            epochStartTime = Date.now();
            processedBatches = 0;
            if (onEpochStart) onEpochStart(epoch, logs);
        },
        onEpochEnd: (epoch, logs) => {
            const epochDuration = Date.now() - epochStartTime;
            const totalDuration = Date.now() - trainStartTime;
            if (onEpochEnd) {
                onEpochEnd(epoch, {
                    ...logs,
                    epochDuration,
                    totalDuration,
                    processedBatches
                });
            }
        },
        onBatchBegin: (batch, logs) => {
            if (onBatchStart) onBatchStart(batch, logs);
        },
        onBatchEnd: (batch, logs) => {
            processedBatches++;
            if (onBatchEnd) onBatchEnd(batch, { ...logs, processedBatches });
        }
    };
}

export function createEarlyStopping(options = {}) {
    const {
        monitor = 'val_loss',
        patience = 5,
        minDelta = 0,
        mode = 'auto',
        baseline = null,
        restoreBestWeights = false
    } = options;

    let wait = 0;
    let bestValue = null;
    let bestEpoch = 0;
    let stopped = false;

    const isImprovement = (current, best) => {
        const actualMode = mode === 'auto'
            ? (monitor.includes('loss') ? 'min' : 'max')
            : mode;

        if (actualMode === 'min') {
            return current < best - minDelta;
        } else {
            return current > best + minDelta;
        }
    };

    return {
        onEpochEnd: (epoch, logs) => {
            const current = logs[monitor];
            if (current === undefined) return { stop: false };

            if (bestValue === null || isImprovement(current, bestValue)) {
                bestValue = current;
                bestEpoch = epoch;
                wait = 0;
            } else {
                wait++;
                if (wait >= patience) {
                    stopped = true;
                    return {
                        stop: true,
                        message: `Early stopping at epoch ${epoch + 1}. Best: ${bestValue.toFixed(4)} at epoch ${bestEpoch + 1}`
                    };
                }
            }
            return { stop: false };
        },
        getState: () => ({ bestValue, bestEpoch, wait, stopped })
    };
}

export function createLearningRateScheduler(options = {}) {
    const {
        schedule = 'step',
        initialLR = 0.001,
        decayRate = 0.1,
        decaySteps = 10,
        staircase = true,
        warmupEpochs = 0
    } = options;

    return (epoch) => {
        if (epoch < warmupEpochs) {
            return initialLR * ((epoch + 1) / warmupEpochs);
        }

        const adjustedEpoch = epoch - warmupEpochs;

        switch (schedule) {
            case 'step':
                const steps = staircase
                    ? Math.floor(adjustedEpoch / decaySteps)
                    : adjustedEpoch / decaySteps;
                return initialLR * Math.pow(decayRate, steps);

            case 'exponential':
                return initialLR * Math.pow(decayRate, adjustedEpoch);

            case 'cosine':
                return initialLR * 0.5 * (1 + Math.cos(Math.PI * adjustedEpoch / decaySteps));

            case 'linear':
                return Math.max(0, initialLR * (1 - adjustedEpoch / decaySteps));

            default:
                return initialLR;
        }
    };
}

export default Profiler;
