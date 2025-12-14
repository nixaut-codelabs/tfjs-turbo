# Changelog

All notable changes to this project will be documented in this file.

## [2.0.0] - 2025-12-14 🎉 STABLE RELEASE

### Highlights
- **Production-Ready**: All beta features stabilized and tested
- **Comprehensive Examples**: 12 example files covering every feature
- **CI-Ready Test Suite**: `bun examples/run_all.js` for automated testing
- **Crash-Proof Checkpoints**: Proven to survive real process termination

### Added
- **Examples Suite** - 12 comprehensive examples doubling as tests
  - `01_basic_lifecycle.js` - Lifecycle management
  - `02_training_custom_data.js` - XOR with custom data + object optimizer
  - `03_training_callbacks.js` - Callback bridge testing
  - `04_checkpoint_resume.js` - Real crash simulation (separate processes)
  - `05_model_io.js` - Save/Load/Summary
  - `06_inference.js` - predict, predictStream, evaluate
  - `07_advanced_run_tidy.js` - run() and tidy() with { tf }
  - `08_memory_management.js` - Memory tracking and leak detection
  - `09_data_utils.js` - Data preprocessing utilities
  - `10_bucket_manager.js` - Shape bucketing
  - `11_profiler_utilities.js` - Profiler, EarlyStopping, LR schedulers
  - `12_constants_exports.js` - All exports verification
  - `run_all.js` - CI runner with fail-fast

- **RAM Optimization** - Stylesheet blocking added to resource filter

### Changed
- `waitForTF()` now uses `typeof window.tf` for consistency
- `package.json` scripts updated: `test:examples` added, soak scripts removed

### Fixed
- Duplicate Examples section in README removed
- All README examples match actual file names

## [2.0.0-beta.5] - 2025-12-14

### Added
- **Custom Dataset Support** for `train()`
  - Use `data: { xs: [[...]], ys: [[...]] }` instead of generator
  - Enables XOR, XNOR, and real dataset training via train() API
  
- **Object Optimizer Format** 
  - New format: `compile: { optimizer: { type: 'adam', learningRate: 0.1 } }`
  - String format still works: `compile: { optimizer: 'adam', learningRate: 0.001 }`

### Changed
- Validation now accepts both custom (xs/ys) and generator (samples/features) data modes
- `train()` API is now sufficient for 80%+ use cases

## [2.0.0-beta.4] - 2025-12-14

### Added
- **Weights Fingerprint Verification** in resume torture test
  - MD5 hash comparison between saved and checkpointed models
  - Confirms weights are correctly preserved across sessions

### Changed
- **README**: Added critical `profileDir` requirement for checkpoint persistence
- **Resume Test**: Now includes deterministic dataset + weights verification
- **API**: `run()` and `tidy()` now pass `{ tf }` object for consistent destructuring
  - Old: `tf.run(async (tf) => ...)`
  - New: `tf.run(async ({ tf }) => ...)`

### Fixed
- Resume torture test now fully validates checkpoint/resume cycle

## [2.0.0-beta.3] - 2025-12-14

### Added
- **Stable Suite Test** (`test_stable_suite.js`)
  - Boot/shutdown loop (10 cycles)
  - Backend switching verification
  - Callback bridge ordering test
  - Predict stress test (500 calls)
  - PredictStream with early break
  - BucketManager LRU eviction test

- **Resume Torture Test** (`test_resume_torture.js`)
  - Two-phase training with checkpoint
  - Resume verification
  - Wrong architecture handling

- **Documentation**
  - `docs/API_SURFACE.md` - Frozen public API
  - `STABLE_CRITERIA.md` - Release checklist
  - `RELEASE_PLAN.md` - Version progression
  - README: Troubleshooting section
  - README: Memory usage guide

- **CI/CD**
  - GitHub Actions workflow (`.github/workflows/ci.yml`)
  - Windows + Linux matrix
  - Node 18/20 support
  - npm pack verification

### Changed
- **Chrome RAM Optimization**
  - Request interception blocks images/fonts/media
  - Added 15+ memory optimization browser flags
  - `--single-process` for reduced overhead
  - `--disable-extensions`, `--disable-plugins`

- **README Improvements**
  - Removed unverified "deprecated" claims
  - Added tfjs-node vs tfjs-turbo comparison table
  - Enhanced security warning for `tf.run()`

### Fixed
- TypeScript types now include all public methods
- Request blocking for unnecessary resources

## [2.0.0-beta.2] - 2025-12-14

### Added
- **Memory Leak Detector**
  - `tf.trackMemory(label)` - Track memory at checkpoints
  - `tf.getMemoryReport()` - Full report with growth analysis
  - `tf.checkMemoryLeak()` - Automatic leak detection with recommendations
  - `tf.clearMemoryLog()` - Reset memory tracking

- **Soak Tests** (examples/)
  - `soak_webgpu_30epoch.js` - WebGPU long-run stability
  - `soak_webgl.js` - WebGL stability test
  - `soak_wasm.js` - WASM 50-epoch + predict stress test

### Changed
- **Major Refactor: Modular Architecture**
  - TensorFlow.js reduced from 823 → 410 lines (50% reduction!)
  - Extracted managers:
    - `MemoryManager` - Memory tracking & leak detection
    - `ModelIOManager` - save/load/summary
    - `PredictManager` - predict/predictStream
    - `TrainingManager` - train/resume/auto-backend
  - No public API changes (full backward compatibility)

### Fixed
- TypeScript types for `oneHotEncode` to accept `number | null`
- TypeScript type assertions for train result

## [2.0.0] - 2025-12-13

### Added
- **Checkpoint & Resume System**
  - IndexedDB checkpoint storage
  - `everyNEpoch` auto-save
  - `includeOptimizer` for optimizer state
  - `resumePolicy`: 'same-bucket' (validates arch+bucket), 'force' (skip validation)
  - `tf.resume()` method for seamless continuation
  
- **Callback Bridge**
  - `onTrainBegin`, `onTrainEnd`
  - `onEpochBegin`, `onEpochEnd`
  - `onBatchBegin`, `onBatchEnd`
  - Events dispatched to Node.js in real-time

- **BucketManager**
  - Text buckets (token length)
  - Image buckets (resolution)
  - Audio buckets (sample length)
  - LRU model cache with `maxCachedModels`
  - Utility: `padSequence`, `truncateSequence`, `getResizeDimensions`

- **Stability Improvements**
  - `protocolTimeout` option (CDP timeout, 0 = unlimited)
  - `profileDir` for persistent Chrome profile (IndexedDB survives restarts)
  - Atomic checkpoint writes (tmp → rename → meta last)
  - Checkpoint status endpoint with `complete` flag

- **Streaming Predict**
  - `tf.predictStream()` async generator
  - Memory-efficient large dataset inference
  - Progress tracking per batch

- **Auto Backend Selection**
  - `backend: 'auto'` option
  - Model complexity analysis
  - Workload-aware recommendations (small → wasm, large → webgpu)

- **Extended Info**
  - `getInfo()` includes uptime, actualBackend
  - WebGPU adapter info (vendor, architecture, device)

- **Config Validation**
  - `inputShape` vs `data.features` mismatch detection
  - Unknown layer type errors
  - Optimizer validation

### Changed
- `checkpoint.key` now auto-generates from model architecture if not specified
- Event prefix changed to `__TFJS_TURBO_EVENT__`
- Browser class now handles event dispatch internally

### Fixed
- CDP timeout on long training sessions
- Memory leaks with proper `tf.engine().startScope()/endScope()`
- Cross-origin issues with `crossorigin="anonymous"` on CDN scripts

## [1.0.1] - 2025-12-13

### Fixed
- OTP authentication issue during npm publish

## [1.0.0] - 2025-12-13

### Added
- Initial release
- TensorFlow.js bridge for Node.js and Bun
- Multiple backends: WebGPU, WebGL, WASM, CPU
- Complete TypeScript definitions
- Model training, prediction, evaluation
- Model save/load functionality
- Backend benchmarking
- Performance profiler
- Data utilities
- Training callbacks (early stopping, learning rate schedulers)
