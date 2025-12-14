/**
 * ModelIOManager - Model save/load/summary operations
 * 
 * Extracted from TensorFlow.js for clean separation of concerns.
 * Uses dependency injection - no circular imports.
 */

import { mkdirSync, writeFileSync, readFileSync, existsSync } from 'fs';
import { join } from 'path';
import chalk from 'chalk';

export class ModelIOManager {
    /**
     * @param {Object} deps - Dependencies
     * @param {Object} deps.browser - Browser instance for evaluate()
     * @param {Object} deps.log - Logger instance
     * @param {Function} deps.formatBytes - Byte formatting utility
     * @param {Function} deps.getBackendInfo - Get current backend info
     */
    constructor(deps) {
        this._browser = deps.browser;
        this._log = deps.log;
        this._formatBytes = deps.formatBytes;
        this._getBackendInfo = deps.getBackendInfo;
    }

    /**
     * Save model to filesystem
     * @param {Object} modelData - Model data with topology and weights
     * @param {string} path - Destination path
     * @returns {Object} Save result with paths and size
     */
    save(modelData, path = './model') {
        if (!modelData?.topology || !modelData?.weightData) {
            throw new Error('Invalid model data');
        }

        mkdirSync(path, { recursive: true });
        const modelPath = join(path, 'model.json');
        const weightsPath = join(path, 'weights.bin');

        const backendInfo = this._getBackendInfo();

        const modelJson = {
            format: 'layers-model',
            generatedBy: 'tfjs-turbo',
            convertedBy: null,
            backend: backendInfo.backend,
            version: backendInfo.version,
            modelTopology: modelData.topology,
            weightsManifest: [{ paths: ['weights.bin'], weights: modelData.weightSpecs }]
        };

        writeFileSync(modelPath, JSON.stringify(modelJson, null, 2));
        writeFileSync(weightsPath, Buffer.from(modelData.weightData));

        const size = modelData.weightData.length;
        this._log.success(`Model saved to ${chalk.bold(path)} (${this._formatBytes(size)})`);

        return { modelPath, weightsPath, size };
    }

    /**
     * Load model from filesystem
     * @param {string} path - Source path
     * @returns {Object} Model data
     */
    load(path) {
        const modelPath = join(path, 'model.json');
        const weightsPath = join(path, 'weights.bin');

        if (!existsSync(modelPath)) throw new Error(`Not found: ${modelPath}`);
        if (!existsSync(weightsPath)) throw new Error(`Not found: ${weightsPath}`);

        const modelJson = JSON.parse(readFileSync(modelPath, 'utf8'));
        const weightData = Array.from(readFileSync(weightsPath));

        this._log.success(`Model loaded from ${chalk.bold(path)}`);

        return {
            topology: modelJson.modelTopology,
            weightSpecs: modelJson.weightsManifest[0].weights,
            weightData,
            meta: {
                backend: modelJson.backend,
                version: modelJson.version,
                generatedBy: modelJson.generatedBy
            }
        };
    }

    /**
     * Get model summary
     * @param {Object} modelData - Model data
     * @returns {Object} Summary with layers, params, size
     */
    async summary(modelData) {
        return this._browser.evaluate(async (modelData) => {
            tf.engine().startScope();
            try {
                const weightData = new Uint8Array(modelData.weightData).buffer;
                const model = await tf.loadLayersModel(tf.io.fromMemory({
                    modelTopology: modelData.topology,
                    weightSpecs: modelData.weightSpecs,
                    weightData
                }));

                const layers = [];
                let totalParams = 0;
                let trainableParams = 0;

                for (const layer of model.layers) {
                    const weights = layer.getWeights();
                    let layerParams = 0;
                    let layerTrainable = 0;

                    for (const w of weights) {
                        const count = w.shape.reduce((a, b) => a * b, 1);
                        layerParams += count;
                        if (layer.trainable) layerTrainable += count;
                    }

                    layers.push({
                        name: layer.name,
                        type: layer.getClassName(),
                        outputShape: layer.outputShape,
                        params: layerParams,
                        trainable: layer.trainable
                    });

                    totalParams += layerParams;
                    trainableParams += layerTrainable;
                }

                model.dispose();

                return {
                    layers,
                    totalParams,
                    trainableParams,
                    nonTrainableParams: totalParams - trainableParams,
                    modelSize: modelData.weightData.length
                };
            } finally {
                tf.engine().endScope();
            }
        }, modelData);
    }

    /**
     * Print formatted model summary
     * @param {Object} modelData - Model data
     * @returns {Object} Summary
     */
    async printSummary(modelData) {
        const summary = await this.summary(modelData);

        console.log('');
        console.log(chalk.cyan.bold('━━━ Model Summary ━━━'));
        console.log('');
        console.log(chalk.gray('┌' + '─'.repeat(60) + '┐'));
        console.log(chalk.gray('│') + chalk.bold(' Layer (type)'.padEnd(30)) + chalk.bold('Output Shape'.padEnd(20)) + chalk.bold('Params'.padStart(10)) + chalk.gray('│'));
        console.log(chalk.gray('├' + '─'.repeat(60) + '┤'));

        for (const layer of summary.layers) {
            const name = `${layer.name} (${layer.type})`.slice(0, 28).padEnd(30);
            const shape = JSON.stringify(layer.outputShape).slice(0, 18).padEnd(20);
            const params = layer.params.toLocaleString().padStart(10);
            console.log(chalk.gray('│') + name + shape + params + chalk.gray('│'));
        }

        console.log(chalk.gray('└' + '─'.repeat(60) + '┘'));
        console.log('');
        console.log(`  Total params: ${chalk.bold(summary.totalParams.toLocaleString())}`);
        console.log(`  Trainable: ${chalk.green(summary.trainableParams.toLocaleString())}`);
        console.log(`  Non-trainable: ${chalk.gray(summary.nonTrainableParams.toLocaleString())}`);
        console.log(`  Model size: ${chalk.cyan(this._formatBytes(summary.modelSize))}`);
        console.log('');

        return summary;
    }
}

export default ModelIOManager;
