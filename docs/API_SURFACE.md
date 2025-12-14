# tfjs-turbo API Surface

> **Version:** 2.0.0-beta.3  
> **Status:** FROZEN for stable release path

This document defines the PUBLIC API. Any breaking changes require a new major version.

---

## TensorFlow Class

### Lifecycle
| Method | Signature | Description |
|--------|-----------|-------------|
| `constructor` | `(options?: TensorFlowOptions)` | Create instance |
| `ready()` | `Promise<TensorFlow>` | Initialize browser and backend |
| `close()` | `Promise<void>` | Shutdown browser and cleanup |
| `isReady()` | `boolean` | Check if initialized |
| `getOptions()` | `Readonly<TensorFlowOptions>` | Get frozen config |
| `getActualBackend()` | `string` | Get resolved backend name |

### Training
| Method | Signature | Description |
|--------|-----------|-------------|
| `train(config)` | `Promise<TrainResult>` | Train a model |
| `resume(config)` | `Promise<TrainResult>` | Resume from checkpoint |
| `analyzeModelComplexity(config)` | `ComplexityAnalysis` | Analyze model for auto-backend |
| `selectBestBackend(config)` | `Promise<BackendSelection>` | Auto-select backend |

### Inference
| Method | Signature | Description |
|--------|-----------|-------------|
| `predict(model, inputs)` | `Promise<number[][]>` | Run inference |
| `predictStream(model, inputs, opts)` | `AsyncGenerator<BatchResult>` | Streaming inference |
| `evaluate(model, x, y, opts)` | `Promise<Record<string, number>>` | Evaluate model |

### Model I/O
| Method | Signature | Description |
|--------|-----------|-------------|
| `save(model, path)` | `SaveResult` | Save to filesystem |
| `load(path)` | `ModelData` | Load from filesystem |
| `summary(model)` | `Promise<ModelSummary>` | Get model summary |
| `printSummary(model)` | `Promise<ModelSummary>` | Print formatted summary |

### Memory Management
| Method | Signature | Description |
|--------|-----------|-------------|
| `trackMemory(label?)` | `Promise<MemoryEntry \| null>` | Track memory snapshot |
| `getMemoryReport()` | `MemoryReport` | Get full memory report |
| `clearMemoryLog()` | `void` | Clear memory tracking |
| `checkMemoryLeak()` | `Promise<LeakCheckResult>` | Detect memory leaks |
| `disposeAll()` | `Promise<void>` | Dispose all tensors |
| `tidy(fn)` | `Promise<T>` | Scoped tensor cleanup |

### Utilities
| Method | Signature | Description |
|--------|-----------|-------------|
| `warmup(iterations?)` | `Promise<{ time: number }>` | JIT warmup |
| `benchmark(options?)` | `Promise<BenchmarkResult>` | Backend comparison |
| `run(code, ...args)` | `Promise<T>` | Execute raw TF.js code |
| `setFlag(name, value)` | `Promise<void>` | Set TF.js flag |
| `getInfo()` | `Promise<RuntimeInfo>` | Get runtime info |
| `getProfile()` | `ProfileResult` | Get profiler data |

### Static
| Method | Signature | Description |
|--------|-----------|-------------|
| `getSystemInfo()` | `SystemInfo` | Get system information |

---

## BucketManager Class

### Constructor
| Method | Signature |
|--------|-----------|
| `constructor` | `(options?: BucketManagerOptions)` |

### Bucket Selection
| Method | Signature | Description |
|--------|-----------|-------------|
| `selectTextBucket(length)` | `{ bucket, padding\|truncate }` | Select text bucket |
| `selectImageBucket(h, w)` | `{ bucket, scale, originalSize }` | Select image bucket |
| `selectAudioBucket(samples)` | `{ bucket, padding\|truncate }` | Select audio bucket |

### Model Cache
| Method | Signature | Description |
|--------|-----------|-------------|
| `setInCache(arch, bucket, backend, model)` | `void` | Cache a model |
| `getFromCache(arch, bucket, backend)` | `Model \| null` | Retrieve cached model |
| `clearCache()` | `void` | Clear all cached models |
| `getStats()` | `CacheStats` | Get cache statistics |

### Static Utilities
| Method | Signature |
|--------|-----------|
| `padSequence(seq, length, value?)` | `{ padded, mask }` |
| `truncateSequence(seq, length)` | `number[]` |
| `getResizeDimensions(h, w, targetH, targetW)` | `{ height, width, scale }` |

---

## Data Utilities (Functions)

| Function | Signature |
|----------|-----------|
| `normalize(data, options?)` | `number[][] \| number[]` |
| `trainTestSplit(x, y, options?)` | `TrainTestSplitResult` |
| `shuffleArray(arr, seed?)` | `T[]` |
| `batchGenerator(x, y, batchSize)` | `BatchIterator` |
| `oneHotEncode(labels, numClasses?)` | `number[][]` |
| `argMax(arr)` | `number` |
| `accuracy(preds, labels)` | `number` |
| `confusionMatrix(preds, labels, numClasses)` | `number[][]` |
| `classificationReport(preds, labels, numClasses)` | `ClassReport[]` |

---

## Callbacks (Functions)

| Function | Signature |
|----------|-----------|
| `createProgressCallback(options?)` | `CallbackObject` |
| `createEarlyStopping(options?)` | `EarlyStoppingCallback` |
| `createLearningRateScheduler(options?)` | `(epoch) => number` |

---

## Constants (Exported)

| Constant | Type |
|----------|------|
| `VALID_BACKENDS` | `readonly ['webgpu', 'webgl', 'wasm', 'cpu', 'auto']` |
| `LAYER_TYPES` | `readonly string[]` |
| `OPTIMIZERS` | `readonly string[]` |
| `DEFAULT_OPTIONS` | `Readonly<TensorFlowOptions>` |
| `DEFAULT_TRAIN_CONFIG` | `Readonly<FitConfig>` |

---

## Exported Classes

| Class | Description |
|-------|-------------|
| `Logger` | Logging utility |
| `Profiler` | Performance profiler |
| `Benchmark` | Backend benchmarking |

---

## Breaking Change Policy

- **Major version (3.0)**: May remove/rename public methods
- **Minor version (2.x)**: May add new methods, no removals
- **Patch version (2.0.x)**: Bug fixes only, no API changes

---

*Last updated: 2024-12-14*
