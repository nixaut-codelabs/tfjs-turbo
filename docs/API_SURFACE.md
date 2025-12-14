# tfjs-turbo API Surface

> **Version:** 2.0.0 (STABLE)  
> **Status:** STABLE – API is frozen  
> **Last updated:** 2025-12-14 13:15

This document defines the **PUBLIC API SURFACE** of `tfjs-turbo`.
Any breaking change requires a **new major version**.

---

## TensorFlow Class

### Lifecycle
| Method | Signature | Description |
|------|----------|------------|
| `constructor` | `(options?: TensorFlowOptions)` | Create a new TensorFlow runtime instance |
| `ready()` | `Promise<TensorFlow>` | Initialize browser, backend and runtime |
| `close()` | `Promise<void>` | Shutdown browser and release all resources |
| `isReady()` | `boolean` | Check if runtime is initialized |
| `getOptions()` | `Readonly<TensorFlowOptions>` | Get frozen runtime options |
| `getActualBackend()` | `string` | Get resolved backend (`webgpu`, `webgl`, `wasm`, `cpu`) |

---

### Training
| Method | Signature | Description |
|------|----------|------------|
| `train(config)` | `Promise<TrainResult>` | Train a model (generator or custom dataset) |
| `resume(config)` | `Promise<TrainResult>` | Resume training from checkpoint |
| `analyzeModelComplexity(config)` | `ComplexityAnalysis` | Analyze model size & ops |
| `selectBestBackend(config)` | `Promise<BackendSelection>` | Auto-select optimal backend |

**Supported data modes**
- Generator mode: `{ samples, features, type }`
- Custom dataset mode: `{ x, y, batchSize?, shuffle? }`

---

### Inference
| Method | Signature | Description |
|------|----------|------------|
| `predict(model, inputs)` | `Promise<number[][]>` | Run inference |
| `predictStream(model, inputs, opts?)` | `AsyncGenerator<BatchResult>` | Streaming inference |
| `evaluate(model, x, y, opts?)` | `Promise<Record<string, number>>` | Evaluate model metrics |

---

### Model I/O
| Method | Signature | Description |
|------|----------|------------|
| `save(model, path)` | `SaveResult` | Save model to filesystem |
| `load(path)` | `ModelData` | Load model from filesystem |
| `summary(model)` | `Promise<ModelSummary>` | Get structured model summary |
| `printSummary(model)` | `Promise<ModelSummary>` | Print formatted summary |

---

### Memory Management
| Method | Signature | Description |
|------|----------|------------|
| `trackMemory(label?)` | `Promise<MemoryEntry \| null>` | Capture memory snapshot |
| `getMemoryReport()` | `MemoryReport` | Get full memory report |
| `clearMemoryLog()` | `void` | Clear memory tracking |
| `checkMemoryLeak()` | `Promise<LeakCheckResult>` | Detect memory leaks |
| `disposeAll()` | `Promise<void>` | Dispose all tracked tensors |
| `tidy(fn)` | `Promise<T>` | Scoped tensor cleanup |

---

### Utilities
| Method | Signature | Description |
|------|----------|------------|
| `warmup(iterations?)` | `Promise<{ time: number }>` | JIT warmup |
| `benchmark(options?)` | `Promise<BenchmarkResult>` | Compare backends |
| `run(fn)` | `Promise<T>` | Execute raw TFJS code inside browser |
| `setFlag(name, value)` | `Promise<void>` | Set TFJS runtime flag |
| `getInfo()` | `Promise<RuntimeInfo>` | Get runtime information |
| `getProfile()` | `ProfileResult` | Get profiler data |

**run() callback context**
```js
await tf.run(async ({ tf }) => {
  // tf === window.tf
});
````

---

### Static Utilities

| Method                       | Signature    | Description                   |
| ---------------------------- | ------------ | ----------------------------- |
| `TensorFlow.getSystemInfo()` | `SystemInfo` | Get system & environment info |

---

## BucketManager Class

### Constructor

| Signature                          |
| ---------------------------------- |
| `(options?: BucketManagerOptions)` |

---

### Bucket Selection

| Method                       | Signature                         | Description            |
| ---------------------------- | --------------------------------- | ---------------------- |
| `selectTextBucket(length)`   | `{ bucket, padding \| truncate }` | Text bucket selection  |
| `selectImageBucket(h, w)`    | `{ bucket, scale, originalSize }` | Image bucket selection |
| `selectAudioBucket(samples)` | `{ bucket, padding \| truncate }` | Audio bucket selection |

---

### Model Cache (LRU)

| Method                                     | Signature       | Description           |
| ------------------------------------------ | --------------- | --------------------- |
| `setInCache(arch, bucket, backend, model)` | `void`          | Cache model           |
| `getFromCache(arch, bucket, backend)`      | `Model \| null` | Retrieve cached model |
| `clearCache()`                             | `void`          | Clear cache           |
| `getStats()`                               | `CacheStats`    | Cache statistics      |

---

### Static Utilities

| Method                                        | Signature                  |
| --------------------------------------------- | -------------------------- |
| `padSequence(seq, length, value?)`            | `{ padded, mask }`         |
| `truncateSequence(seq, length)`               | `number[]`                 |
| `getResizeDimensions(h, w, targetH, targetW)` | `{ height, width, scale }` |

---

## Data Utilities (Functions)

| Function                                          | Signature                |
| ------------------------------------------------- | ------------------------ |
| `normalize(data, options?)`                       | `number[] \| number[][]` |
| `trainTestSplit(x, y, options?)`                  | `TrainTestSplitResult`   |
| `shuffleArray(arr, seed?)`                        | `T[]`                    |
| `batchGenerator(x, y, batchSize)`                 | `BatchIterator`          |
| `oneHotEncode(labels, numClasses?)`               | `number[][]`             |
| `argMax(arr)`                                     | `number`                 |
| `accuracy(preds, labels)`                         | `number`                 |
| `confusionMatrix(preds, labels, numClasses)`      | `number[][]`             |
| `classificationReport(preds, labels, numClasses)` | `ClassReport[]`          |

---

## Callbacks

| Function                                | Signature               |
| --------------------------------------- | ----------------------- |
| `createProgressCallback(options?)`      | `CallbackObject`        |
| `createEarlyStopping(options?)`         | `EarlyStoppingCallback` |
| `createLearningRateScheduler(options?)` | `(epoch) => number`     |

---

## Constants (Exported)

| Constant               | Type                                                  |
| ---------------------- | ----------------------------------------------------- |
| `VALID_BACKENDS`       | `readonly ['webgpu', 'webgl', 'wasm', 'cpu', 'auto']` |
| `LAYER_TYPES`          | `readonly string[]`                                   |
| `OPTIMIZERS`           | `readonly string[]`                                   |
| `DEFAULT_OPTIONS`      | `Readonly<TensorFlowOptions>`                         |
| `DEFAULT_TRAIN_CONFIG` | `Readonly<TrainConfig>`                               |

---

## Exported Classes

| Class       | Description                  |
| ----------- | ---------------------------- |
| `Logger`    | Logging utility              |
| `Profiler`  | Performance profiler         |
| `Benchmark` | Backend benchmarking utility |

---

## Breaking Change Policy

* **Major (3.0)** – Breaking API changes
* **Minor (2.x)** – New features, no removals
* **Patch (2.0.x)** – Bug fixes only

---

> This API surface is **stable and production-ready** as of v2.0.0.