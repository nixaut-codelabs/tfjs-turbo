/**
 * MemoryManager - Memory tracking and leak detection
 * 
 * Extracted from TensorFlow.js for clean separation of concerns.
 * Uses dependency injection - no circular imports.
 */

export class MemoryManager {
    /**
     * @param {Object} deps - Dependencies
     * @param {Object} deps.browser - Browser instance for evaluate()
     * @param {Object} deps.log - Logger instance
     * @param {number} deps.leakThreshold - Memory spike threshold in MB
     */
    constructor(deps) {
        this._browser = deps.browser;
        this._log = deps.log;
        this._leakThreshold = deps.leakThreshold || 50;
        this._memoryLog = [];
    }

    /**
     * Track memory at a specific point
     * @param {string} label - Label for this measurement
     * @returns {Object|null} Memory entry with delta
     */
    async trackMemory(label = '') {
        if (!this._browser?.page) return null;

        const memory = await this._browser.evaluate(() => tf.memory());
        const entry = {
            label,
            timestamp: Date.now(),
            numTensors: memory.numTensors,
            numBytes: memory.numBytes,
            numDataBuffers: memory.numDataBuffers,
            unreliable: memory.unreliable
        };

        if (this._memoryLog.length > 0) {
            const prev = this._memoryLog[this._memoryLog.length - 1];
            entry.deltaTensors = entry.numTensors - prev.numTensors;
            entry.deltaBytes = entry.numBytes - prev.numBytes;
            entry.deltaMB = entry.deltaBytes / (1024 * 1024);

            if (entry.deltaMB > this._leakThreshold) {
                this._log.warn(
                    `Memory spike detected [${label}]: +${entry.deltaMB.toFixed(1)}MB ` +
                    `(threshold: ${this._leakThreshold}MB)`
                );
            }
        }

        this._memoryLog.push(entry);
        return entry;
    }

    /**
     * Get full memory report with summary
     * @returns {Object} Report with entries and summary
     */
    getMemoryReport() {
        if (this._memoryLog.length === 0) {
            return { entries: [], summary: null };
        }

        const deltas = this._memoryLog
            .filter(e => e.deltaMB !== undefined)
            .map(e => e.deltaMB);

        const summary = {
            entries: this._memoryLog.length,
            initialBytes: this._memoryLog[0].numBytes,
            finalBytes: this._memoryLog[this._memoryLog.length - 1].numBytes,
            totalGrowthMB: (this._memoryLog[this._memoryLog.length - 1].numBytes -
                this._memoryLog[0].numBytes) / (1024 * 1024),
            avgDeltaMB: deltas.length > 0
                ? deltas.reduce((a, b) => a + b, 0) / deltas.length
                : 0,
            maxDeltaMB: deltas.length > 0 ? Math.max(...deltas) : 0,
            minDeltaMB: deltas.length > 0 ? Math.min(...deltas) : 0,
            leakSuspected: false
        };

        summary.leakSuspected = summary.avgDeltaMB > 10 ||
            summary.totalGrowthMB > this._leakThreshold * 2;

        return {
            entries: this._memoryLog,
            summary
        };
    }

    /**
     * Clear all memory log entries
     */
    clearMemoryLog() {
        this._memoryLog = [];
    }

    /**
     * Check for memory leaks
     * @returns {Object} Leak check result with recommendation
     */
    checkMemoryLeak() {
        const report = this.getMemoryReport();

        if (!report.summary) {
            return { checked: false, reason: 'No memory data collected' };
        }

        return {
            checked: true,
            leakSuspected: report.summary.leakSuspected,
            totalGrowthMB: report.summary.totalGrowthMB,
            avgDeltaMB: report.summary.avgDeltaMB,
            recommendation: report.summary.leakSuspected
                ? 'Consider using tf.disposeAll() or check for undisposed tensors'
                : 'Memory usage appears stable'
        };
    }

    /**
     * Get current memory log length
     */
    getLogLength() {
        return this._memoryLog.length;
    }
}

export default MemoryManager;
