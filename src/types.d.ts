export interface TensorFlowOptions {
    backend?: 'webgpu' | 'webgl' | 'wasm' | 'cpu';
    version?: string;
    port?: number;
    headless?: boolean;
    verbose?: boolean;
    debug?: boolean;
    chromePath?: string | null;
    timeout?: number;
    memory?: number;
    simd?: boolean;
    threads?: number;
    browserArgs?: string[];
    cache?: boolean;
    powerPreference?: 'high-performance' | 'low-power';
}

export interface LayerConfig {
    type: 'dense' | 'conv2d' | 'conv1d' | 'maxPooling2d' | 'maxPooling1d' |
    'flatten' | 'dropout' | 'batchNormalization' | 'lstm' | 'gru' |
    'embedding' | 'globalAveragePooling2d' | 'activation';
    units?: number;
    activation?: string;
    inputShape?: number[];
    rate?: number;
    filters?: number;
    kernelSize?: number | number[];
    poolSize?: number | number[];
    returnSequences?: boolean;
    inputDim?: number;
    outputDim?: number;
}

export interface CompileConfig {
    /** Optimizer: string format ('adam') or object format ({ type: 'adam', learningRate: 0.01 }) */
    optimizer?: 'adam' | 'sgd' | 'rmsprop' | 'adamax' | 'adadelta' | 'adagrad' | {
        type: 'adam' | 'sgd' | 'rmsprop' | 'adamax' | 'adadelta' | 'adagrad';
        learningRate?: number;
    };
    loss?: string;
    metrics?: string[];
    /** Learning rate (only used with string optimizer format) */
    learningRate?: number;
}

export interface DataConfig {
    xs?: number[][];
    ys?: number[][];
    samples?: number;
    features?: number;
    type?: 'binary' | 'multiclass' | 'regression';
    numClasses?: number;
}

export interface FitConfig {
    epochs?: number;
    batchSize?: number;
    validationSplit?: number;
    shuffle?: boolean;
    verbose?: boolean;
}

export interface TrainConfig {
    layers: LayerConfig[];
    compile?: CompileConfig;
    data: DataConfig;
    fit?: FitConfig;
}

export interface TrainHistory {
    loss: number[];
    accuracy: number[];
    val_loss: number[];
    val_accuracy: number[];
}

export interface ModelData {
    topology: object;
    weightSpecs: object[];
    weightData: number[];
    meta?: {
        backend?: string;
        version?: string;
        generatedBy?: string;
    };
}

export interface TrainResult {
    history: TrainHistory;
    model: ModelData;
    time: number;
    modelSize: number;
}

export interface SaveResult {
    modelPath: string;
    weightsPath: string;
    size: number;
}

export interface RuntimeInfo {
    backend: string;
    version: string;
    memory: {
        numTensors: number;
        numDataBuffers: number;
        numBytes: number;
        unreliable?: boolean;
    };
    flags: Record<string, any>;
}

export interface SystemInfo {
    runtime: 'node' | 'bun';
    version: string;
    memory: number;
    cpus: number;
    cpuModel: string;
    platform: string;
    arch: string;
}

export interface BenchmarkOptions {
    backends?: ('webgpu' | 'webgl' | 'wasm' | 'cpu')[];
    sizes?: ('small' | 'medium' | 'large')[];
    warmupRuns?: number;
    testRuns?: number;
    onProgress?: (progress: BenchmarkProgress) => void;
}

export interface BenchmarkProgress {
    phase: string;
    backend: string;
    size: string;
    current: number;
    total: number;
    percent: number;
}

export interface BenchmarkResult {
    results: BenchmarkSingleResult[];
    failed: BenchmarkSingleResult[];
    byBackend: Record<string, BenchmarkSingleResult[]>;
    rankings: { rank: number; backend: string; avgTime: number }[];
    fastest: string | null;
    summary: string;
}

export interface BenchmarkSingleResult {
    backend: string;
    size: string;
    success: boolean;
    error?: string;
    avg?: number;
    min?: number;
    max?: number;
    std?: number;
    samplesPerSecond?: number;
}

export interface ModelSummary {
    layers: {
        name: string;
        type: string;
        outputShape: number[];
        params: number;
        trainable: boolean;
    }[];
    totalParams: number;
    trainableParams: number;
    nonTrainableParams: number;
    modelSize: number;
}

export interface ProfileEntry {
    label: string;
    duration: number;
    memoryDelta: {
        heapUsed: number;
        heapTotal: number;
        external: number;
    };
    timestamp: string;
}

export interface EarlyStoppingOptions {
    monitor?: string;
    patience?: number;
    minDelta?: number;
    mode?: 'auto' | 'min' | 'max';
    baseline?: number | null;
    restoreBestWeights?: boolean;
}

export interface LearningRateSchedulerOptions {
    schedule?: 'step' | 'exponential' | 'cosine' | 'linear';
    initialLR?: number;
    decayRate?: number;
    decaySteps?: number;
    staircase?: boolean;
    warmupEpochs?: number;
}

export interface TrainTestSplitResult<T> {
    xTrain: T[];
    yTrain: T[];
    xTest: T[];
    yTest: T[];
}

export declare class TensorFlow {
    constructor(options?: TensorFlowOptions);

    // Lifecycle
    ready(): Promise<TensorFlow>;
    close(): Promise<void>;
    isReady(): boolean;
    getOptions(): Readonly<TensorFlowOptions>;
    getActualBackend(): string;

    // Training
    train(config: TrainConfig): Promise<TrainResult>;
    resume(config: TrainConfig): Promise<TrainResult>;
    analyzeModelComplexity(config: TrainConfig): { estimatedParams: number; recommendation: string; hasConv: boolean; hasLSTM: boolean };
    selectBestBackend(config: TrainConfig): Promise<{ selected: string; analysis: any; available: string[] }>;

    // Inference
    predict(modelData: ModelData, inputs: number[][]): Promise<number[][]>;
    predictStream(modelData: ModelData, inputs: number[][], options?: { batchSize?: number }): AsyncGenerator<{ batchIndex: number; totalBatches: number; predictions: number[][]; progress: number }>;
    evaluate(modelData: ModelData, xTest: number[][], yTest: number[][], options?: { batchSize?: number; loss?: string; metrics?: string[] }): Promise<Record<string, number>>;

    // Model IO
    save(modelData: ModelData, path?: string): SaveResult;
    load(path: string): ModelData;
    summary(modelData: ModelData): Promise<ModelSummary>;
    printSummary(modelData: ModelData): Promise<ModelSummary>;

    // Memory Management
    trackMemory(label?: string): Promise<{ label: string; numTensors: number; numBytes: number; deltaMB?: number } | null>;
    getMemoryReport(): { entries: any[]; summary: { totalGrowthMB: number; avgDeltaMB: number; leakSuspected: boolean } | null };
    clearMemoryLog(): void;
    checkMemoryLeak(): Promise<{ checked: boolean; leakSuspected?: boolean; totalGrowthMB?: number; recommendation?: string }>;
    disposeAll(): Promise<void>;
    /** Execute code with { tf } object. Usage: tidy(({ tf }) => tf.tensor([1,2,3])) */
    tidy<T>(fn: (ctx: { tf: any }) => T | Promise<T>): Promise<T>;

    // Utilities
    warmup(iterations?: number): Promise<{ time: number }>;
    benchmark(options?: BenchmarkOptions): Promise<BenchmarkResult>;
    /** Execute arbitrary TF.js code. Callback receives { tf }. Usage: run(async ({ tf }) => tf.tensor([1,2,3])) */
    run<T = any>(code: ((ctx: { tf: any }, ...args: any[]) => T | Promise<T>) | string, ...args: any[]): Promise<T>;
    setFlag(name: string, value: any): Promise<void>;
    getInfo(): Promise<RuntimeInfo>;
    getProfile(): { entries: ProfileEntry[]; summary: Record<string, { count: number; totalTime: number; avgTime: number }> };

    static getSystemInfo(): SystemInfo;
}

export declare class Logger {
    constructor(verbose?: boolean, debug?: boolean);
    setVerbose(value: boolean): void;
    setDebug(value: boolean): void;
    info(...args: any[]): void;
    success(...args: any[]): void;
    warn(...args: any[]): void;
    error(...args: any[]): void;
    debug(...args: any[]): void;
    browser(text: string): void;
    metric(label: string, value: any, unit?: string): void;
    table(data: Record<string, any>): void;
    divider(): void;
    header(text: string): void;
    banner(text: string): void;
}

export declare class Profiler {
    start(label: string): void;
    end(label: string): ProfileEntry | null;
    measure<T>(label: string, fn: () => Promise<T>): Promise<{ result: T; profile: ProfileEntry | null }>;
    getEntries(): ProfileEntry[];
    getSummary(): Record<string, { count: number; totalTime: number; avgTime: number }>;
    clear(): void;
}

export declare class Benchmark {
    constructor(logger: Logger);
    runAll(browser: any, options?: BenchmarkOptions): Promise<BenchmarkResult>;
    getResults(): BenchmarkSingleResult[];
}

export declare function createProgressCallback(options?: {
    onEpochStart?: (epoch: number, logs: any) => void;
    onEpochEnd?: (epoch: number, logs: any) => void;
    onBatchStart?: (batch: number, logs: any) => void;
    onBatchEnd?: (batch: number, logs: any) => void;
    onTrainStart?: (logs: any) => void;
    onTrainEnd?: (logs: any) => void;
    verbose?: boolean;
}): object;

export declare function createEarlyStopping(options?: EarlyStoppingOptions): {
    onEpochEnd: (epoch: number, logs: any) => { stop: boolean; message?: string };
    getState: () => { bestValue: number | null; bestEpoch: number; wait: number; stopped: boolean };
};

export declare function createLearningRateScheduler(options?: LearningRateSchedulerOptions): (epoch: number) => number;

export declare function normalize(data: number[][] | number[], options?: { method?: 'minmax' | 'zscore' | 'standard' | 'maxabs'; axis?: number }): number[][] | number[];
export declare function trainTestSplit<T>(x: T[], y: T[], options?: { testSize?: number; shuffle?: boolean; seed?: number | null }): TrainTestSplitResult<T>;
export declare function shuffleArray<T>(arr: T[], seed?: number | null): T[];
export declare function batchGenerator<T>(x: T[], y: T[], batchSize: number): { [Symbol.iterator](): Iterator<{ x: T[]; y: T[]; batchIndex: number; totalBatches: number }>; length: number };
export declare function oneHotEncode(labels: number[], numClasses?: number | null): number[][];
export declare function argMax(arr: number[]): number;
export declare function accuracy(predictions: number[][] | number[], labels: number[][] | number[]): number;
export declare function confusionMatrix(predictions: number[][] | number[], labels: number[][] | number[], numClasses: number): number[][];
export declare function classificationReport(predictions: number[][] | number[], labels: number[][] | number[], numClasses: number): { class: number; precision: number; recall: number; f1: number; support: number }[];

export declare function getSystemInfo(): SystemInfo;
export declare function getCpuCount(): number;
export declare function getSystemMemory(): number;
export declare function formatBytes(bytes: number): string;
export declare function formatDuration(ms: number): string;

export declare const VALID_BACKENDS: readonly ['webgpu', 'webgl', 'wasm', 'cpu'];
export declare const LAYER_TYPES: readonly string[];
export declare const OPTIMIZERS: readonly string[];
export declare const DEFAULT_OPTIONS: Readonly<TensorFlowOptions>;
export declare const DEFAULT_TRAIN_CONFIG: Readonly<FitConfig>;

export default TensorFlow;
