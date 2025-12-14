export const CHROME_PATHS = Object.freeze([
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    'C:\\Program Files (x86)\\Google\\Chrome\\Application\\chrome.exe',
    process.env.LOCALAPPDATA + '\\Google\\Chrome\\Application\\chrome.exe',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium-browser',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
]);

export const BROWSER_ARGS = Object.freeze([
    // GPU / WebGPU
    '--enable-webgpu',
    '--enable-unsafe-webgpu',
    '--use-angle=d3d11',
    '--enable-features=Vulkan,WebGPU',
    '--ignore-gpu-blocklist',
    '--enable-gpu-rasterization',

    // Sandbox (required for Puppeteer)
    '--no-sandbox',
    '--disable-setuid-sandbox',

    // Memory Optimization
    '--disable-dev-shm-usage',
    '--disable-extensions',
    '--disable-plugins',
    '--disable-default-apps',
    '--disable-sync',
    '--disable-translate',
    '--disable-hang-monitor',
    '--disable-client-side-phishing-detection',
    '--disable-component-update',
    '--disable-domain-reliability',
    '--single-process',           // Reduces memory by not spawning extra processes
    '--memory-pressure-off',       // Prevents aggressive GC on low memory

    // Performance (prevent throttling)
    '--disable-background-timer-throttling',
    '--disable-backgrounding-occluded-windows',
    '--disable-renderer-backgrounding'
]);

export const TURBO_BROWSER_ARGS = Object.freeze([
    '--disable-gpu-driver-bug-workarounds',
    '--disable-software-rasterizer',
    '--enable-zero-copy',
    '--enable-gpu-memory-buffer-video-frames'
]);

export const VALID_BACKENDS = Object.freeze(['webgpu', 'webgl', 'wasm', 'cpu', 'auto']);

export const VALID_POWER_PREFS = Object.freeze(['high-performance', 'low-power']);

export const LAYER_TYPES = Object.freeze([
    'dense', 'conv2d', 'conv1d', 'maxPooling2d', 'maxPooling1d',
    'flatten', 'dropout', 'batchNormalization', 'lstm', 'gru',
    'embedding', 'globalAveragePooling2d', 'activation'
]);

export const OPTIMIZERS = Object.freeze([
    'adam', 'sgd', 'rmsprop', 'adamax', 'adadelta', 'adagrad'
]);

export const MAX_MEMORY_MB = 8192;
export const DEFAULT_MEMORY_MB = 4096;

export const DEFAULT_OPTIONS = Object.freeze({
    backend: 'wasm',
    version: 'latest',
    port: 3000,
    headless: true,
    verbose: false,
    debug: false,
    chromePath: null,
    timeout: 60000,
    protocolTimeout: 0,
    profileDir: null,
    checkpointDir: './.tfjs-turbo-checkpoints',
    memory: 'auto',
    simd: true,
    threads: 'auto',
    browserArgs: [],
    cache: true,
    powerPreference: 'high-performance',
    turboMode: false,
    autoScope: true,
    events: true
});

export const DEFAULT_TRAIN_CONFIG = Object.freeze({
    epochs: 10,
    batchSize: 32,
    learningRate: 0.001,
    optimizer: 'adam',
    loss: 'meanSquaredError',
    metrics: ['accuracy'],
    validationSplit: 0,
    shuffle: true,
    verbose: true
});

export const DEFAULT_CHECKPOINT_CONFIG = Object.freeze({
    enabled: false,
    everyNEpoch: 1,
    scheme: 'indexeddb',
    key: null,
    includeOptimizer: true,
    keepLast: 3,
    resumePolicy: 'same-bucket'
});

export const RESUME_POLICIES = Object.freeze(['same-bucket', 'force', 'adapt']);

export const MODEL_COMPLEXITY_THRESHOLDS = Object.freeze({
    smallParams: 100000,
    mediumParams: 1000000,
    smallBatch: 64,
    mediumBatch: 256
});

export const BACKEND_RECOMMENDATIONS = Object.freeze({
    small: 'wasm',
    medium: 'webgl',
    large: 'webgpu'
});

export const EVENT_PREFIX = '__TFJS_TURBO_EVENT__';
