export function generateHTML(backend, version, options = {}) {
    const v = version === 'latest' ? '' : `@${version}`;
    const { simd = true, threads = 1 } = options;

    const scripts = {
        webgpu: `<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs${v}" crossorigin="anonymous"></script>
                 <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-webgpu${v}" crossorigin="anonymous"></script>`,
        webgl: `<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs${v}" crossorigin="anonymous"></script>`,
        wasm: `<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs${v}" crossorigin="anonymous"></script>
               <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm${v}/dist/tf-backend-wasm.js" crossorigin="anonymous"></script>`,
        cpu: `<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs${v}" crossorigin="anonymous"></script>`
    };

    return `<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>tfjs-turbo</title>
    ${scripts[backend] || scripts.wasm}
</head>
<body></body>
</html>`;
}

export function generateInitScript(backend, threads) {
    return `
        (async function() {
            try {
                if ('${backend}' === 'wasm' && typeof tf.wasm !== 'undefined') {
                    if (${threads} > 0) tf.wasm.setThreadsCount(${threads});
                }
                await tf.setBackend('${backend}');
                await tf.ready();
                return {
                    success: true,
                    backend: tf.getBackend(),
                    version: tf.version.tfjs
                };
            } catch (e) {
                return { success: false, error: e.message, stack: e.stack };
            }
        })()
    `;
}

export function generateTrainScript() {
    return `
        function emitEvent(prefix, type, data) {
            console.log(prefix + JSON.stringify({ type, ...data, timestamp: Date.now() }));
        }

        function generateArchId(layers) {
            return layers.map(l => l.type + (l.units || l.filters || '')).join('-');
        }

        async function trainModel(config) {
            const eventPrefix = config.eventPrefix || '__TFJS_TURBO_EVENT__';
            const checkpoint = config.checkpoint || {};
            const checkpointKey = checkpoint.key || ('tfjs-ckpt-' + generateArchId(config.layers));
            const resumePolicy = checkpoint.resumePolicy || 'same-bucket';
            const bucketShape = config.bucketShape || null;
            const archId = generateArchId(config.layers);
            
            let model;
            let initialEpoch = config.fit?.initialEpoch || 0;
            
            if (checkpoint.resume) {
                try {
                    const models = await tf.io.listModels();
                    const idbKey = 'indexeddb://' + checkpointKey;
                    
                    if (models[idbKey]) {
                        const metaStr = localStorage.getItem('turbo-ckpt-meta-' + checkpointKey);
                        let savedMeta = {};
                        
                        if (metaStr) {
                            savedMeta = JSON.parse(metaStr);
                        }
                        
                        if (resumePolicy === 'same-bucket') {
                            if (savedMeta.bucketShape && bucketShape) {
                                const savedBucket = JSON.stringify(savedMeta.bucketShape);
                                const currentBucket = JSON.stringify(bucketShape);
                                
                                if (savedBucket !== currentBucket) {
                                    throw new Error(
                                        'Checkpoint bucket mismatch: expected ' + savedBucket + 
                                        ' but got ' + currentBucket + 
                                        '. Use resumePolicy: "force" to override.'
                                    );
                                }
                            }
                            
                            if (savedMeta.archId && savedMeta.archId !== archId) {
                                throw new Error(
                                    'Checkpoint architecture mismatch: expected ' + savedMeta.archId + 
                                    ' but got ' + archId + 
                                    '. Use resumePolicy: "force" to override.'
                                );
                            }
                        }
                        
                        model = await tf.loadLayersModel(idbKey);
                        const savedEpoch = localStorage.getItem('turbo-ckpt-epoch-' + checkpointKey);
                        if (savedEpoch) {
                            initialEpoch = parseInt(savedEpoch, 10);
                        }
                        console.log('Resumed from checkpoint at epoch ' + initialEpoch);
                    }
                } catch (e) {
                    if (e.message.includes('mismatch')) {
                        throw e;
                    }
                    console.warn('Failed to load checkpoint:', e.message);
                }
            }
            
            if (!model) {
                model = tf.sequential();

                const layerTypes = {
                    dense: tf.layers.dense,
                    conv2d: tf.layers.conv2d,
                    conv1d: tf.layers.conv1d,
                    maxPooling2d: tf.layers.maxPooling2d,
                    maxPooling1d: tf.layers.maxPooling1d,
                    flatten: tf.layers.flatten,
                    dropout: tf.layers.dropout,
                    batchNormalization: tf.layers.batchNormalization,
                    lstm: tf.layers.lstm,
                    gru: tf.layers.gru,
                    embedding: tf.layers.embedding,
                    globalAveragePooling2d: tf.layers.globalAveragePooling2d,
                    activation: tf.layers.activation
                };

                for (const layer of config.layers) {
                    const cfg = { ...layer };
                    const type = cfg.type;
                    delete cfg.type;
                    if (!layerTypes[type]) throw new Error('Unknown layer type: ' + type);
                    model.add(layerTypes[type](cfg));
                }
            }

            const optimizers = {
                adam: tf.train.adam,
                sgd: tf.train.sgd,
                rmsprop: tf.train.rmsprop,
                adamax: tf.train.adamax,
                adadelta: tf.train.adadelta,
                adagrad: tf.train.adagrad
            };

            const compile = config.compile || {};
            
            // Support both string and object optimizer format
            let optimizer;
            if (typeof compile.optimizer === 'object') {
                // Object format: { type: 'adam', learningRate: 0.01 }
                const optType = compile.optimizer.type || 'adam';
                const lr = compile.optimizer.learningRate || 0.001;
                const optFn = optimizers[optType];
                if (!optFn) throw new Error('Unknown optimizer: ' + optType);
                optimizer = optFn(lr);
            } else {
                // String format: 'adam'
                const optFn = optimizers[compile.optimizer || 'adam'];
                optimizer = optFn(compile.learningRate || 0.001);
            }
            
            model.compile({
                optimizer: optimizer,
                loss: compile.loss || 'meanSquaredError',
                metrics: compile.metrics || ['accuracy']
            });

            let xs, ys;
            if (config.data.xs && config.data.ys) {
                xs = tf.tensor(config.data.xs);
                ys = tf.tensor(config.data.ys);
            } else {
                const d = config.data;
                xs = tf.randomNormal([d.samples, d.features]);
                
                if (d.type === 'multiclass') {
                    const labels = tf.randomUniform([d.samples], 0, d.numClasses || 10, 'int32');
                    ys = tf.oneHot(labels, d.numClasses || 10);
                    labels.dispose();
                } else if (d.type === 'regression') {
                    ys = tf.randomNormal([d.samples, 1]);
                } else {
                    ys = tf.randomUniform([d.samples, 1]).round();
                }
            }

            const fit = config.fit || {};
            const epochs = fit.epochs || 10;
            const history = { loss: [], accuracy: [], val_loss: [], val_accuracy: [] };
            const startTime = performance.now();
            
            emitEvent(eventPrefix, 'trainBegin', { epochs, initialEpoch });

            await model.fit(xs, ys, {
                epochs,
                initialEpoch,
                batchSize: fit.batchSize || 32,
                validationSplit: fit.validationSplit || 0,
                shuffle: fit.shuffle !== false,
                verbose: 0,
                callbacks: {
                    onEpochBegin: (epoch, logs) => {
                        emitEvent(eventPrefix, 'epochBegin', { epoch, logs });
                    },
                    onEpochEnd: async (epoch, logs) => {
                        history.loss.push(logs.loss);
                        history.accuracy.push(logs.acc || 0);
                        if (logs.val_loss !== undefined) history.val_loss.push(logs.val_loss);
                        if (logs.val_acc !== undefined) history.val_accuracy.push(logs.val_acc);
                        
                        emitEvent(eventPrefix, 'epochEnd', { epoch, logs: { 
                            loss: logs.loss, 
                            acc: logs.acc || 0,
                            val_loss: logs.val_loss,
                            val_acc: logs.val_acc
                        }});
                        
                        if (fit.verbose !== false) {
                            console.log('  → Epoch ' + (epoch + 1) + '/' + epochs + ' - loss: ' + logs.loss.toFixed(4) + ', acc: ' + (logs.acc || 0).toFixed(4));
                        }
                        
                        if (checkpoint.enabled && (epoch + 1) % (checkpoint.everyNEpoch || 1) === 0) {
                            try {
                                await model.save('indexeddb://' + checkpointKey, { 
                                    includeOptimizer: checkpoint.includeOptimizer !== false 
                                });
                                localStorage.setItem('turbo-ckpt-epoch-' + checkpointKey, String(epoch + 1));
                                localStorage.setItem('turbo-ckpt-meta-' + checkpointKey, JSON.stringify({
                                    archId: archId,
                                    bucketShape: bucketShape,
                                    epoch: epoch + 1,
                                    loss: logs.loss,
                                    savedAt: new Date().toISOString()
                                }));
                                console.log('  💾 Checkpoint saved at epoch ' + (epoch + 1));
                            } catch (e) {
                                console.warn('Checkpoint save failed:', e.message);
                            }
                        }
                    },
                    onBatchBegin: (batch, logs) => {
                        emitEvent(eventPrefix, 'batchBegin', { batch, logs });
                    },
                    onBatchEnd: (batch, logs) => {
                        emitEvent(eventPrefix, 'batchEnd', { batch, logs: { loss: logs.loss } });
                    }
                }
            });

            const time = performance.now() - startTime;
            
            emitEvent(eventPrefix, 'trainEnd', { time, epochs: epochs - initialEpoch });

            const savedModel = await new Promise((resolve) => {
                model.save(tf.io.withSaveHandler(async (artifacts) => {
                    resolve({
                        topology: artifacts.modelTopology,
                        weightSpecs: artifacts.weightSpecs,
                        weightData: Array.from(new Uint8Array(artifacts.weightData))
                    });
                    return { modelArtifactsInfo: { dateSaved: new Date() } };
                }));
            });

            const modelSize = savedModel.weightData.length;
            xs.dispose();
            ys.dispose();
            model.dispose();

            return { 
                history, 
                model: savedModel, 
                time, 
                modelSize,
                initialEpoch,
                finalEpoch: epochs
            };
        }
    `;
}

export function generatePredictScript() {
    return `
        async function predict(modelData, inputs) {
            const weightData = new Uint8Array(modelData.weightData).buffer;
            const model = await tf.loadLayersModel(tf.io.fromMemory({
                modelTopology: modelData.topology,
                weightSpecs: modelData.weightSpecs,
                weightData
            }));

            const inputTensor = tf.tensor2d(inputs);
            const output = model.predict(inputTensor);
            const result = await output.array();

            inputTensor.dispose();
            output.dispose();
            model.dispose();

            return result;
        }
    `;
}
