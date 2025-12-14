export function normalize(data, options = {}) {
    const { method = 'minmax', axis = 0 } = options;

    if (!Array.isArray(data) || data.length === 0) {
        throw new Error('Data must be a non-empty array');
    }

    const isMatrix = Array.isArray(data[0]);

    if (!isMatrix) {
        return normalizeVector(data, method);
    }

    const numCols = data[0].length;
    const result = data.map(row => [...row]);

    for (let col = 0; col < numCols; col++) {
        const column = data.map(row => row[col]);
        const normalized = normalizeVector(column, method);
        for (let row = 0; row < data.length; row++) {
            result[row][col] = normalized[row];
        }
    }

    return result;
}

function normalizeVector(arr, method) {
    const min = Math.min(...arr);
    const max = Math.max(...arr);
    const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
    const std = Math.sqrt(arr.reduce((sq, n) => sq + Math.pow(n - mean, 2), 0) / arr.length);

    switch (method) {
        case 'minmax':
            const range = max - min || 1;
            return arr.map(v => (v - min) / range);

        case 'zscore':
        case 'standard':
            const s = std || 1;
            return arr.map(v => (v - mean) / s);

        case 'maxabs':
            const absMax = Math.max(Math.abs(min), Math.abs(max)) || 1;
            return arr.map(v => v / absMax);

        default:
            return arr;
    }
}

export function trainTestSplit(x, y, options = {}) {
    const { testSize = 0.2, shuffle = true, seed = null } = options;

    if (x.length !== y.length) {
        throw new Error('x and y must have the same length');
    }

    const indices = Array.from({ length: x.length }, (_, i) => i);

    if (shuffle) {
        shuffleArray(indices, seed);
    }

    const splitIndex = Math.floor(x.length * (1 - testSize));

    const trainIndices = indices.slice(0, splitIndex);
    const testIndices = indices.slice(splitIndex);

    return {
        xTrain: trainIndices.map(i => x[i]),
        yTrain: trainIndices.map(i => y[i]),
        xTest: testIndices.map(i => x[i]),
        yTest: testIndices.map(i => y[i])
    };
}

export function shuffleArray(arr, seed = null) {
    const random = seed !== null ? seededRandom(seed) : Math.random;

    for (let i = arr.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [arr[i], arr[j]] = [arr[j], arr[i]];
    }

    return arr;
}

function seededRandom(seed) {
    let s = seed;
    return () => {
        s = (s * 1103515245 + 12345) & 0x7fffffff;
        return s / 0x7fffffff;
    };
}

export function batchGenerator(x, y, batchSize) {
    const numBatches = Math.ceil(x.length / batchSize);

    return {
        *[Symbol.iterator]() {
            for (let i = 0; i < numBatches; i++) {
                const start = i * batchSize;
                const end = Math.min(start + batchSize, x.length);
                yield {
                    x: x.slice(start, end),
                    y: y.slice(start, end),
                    batchIndex: i,
                    totalBatches: numBatches
                };
            }
        },
        length: numBatches
    };
}

export function oneHotEncode(labels, numClasses = null) {
    const uniqueLabels = [...new Set(labels)].sort((a, b) => a - b);
    const classes = numClasses || uniqueLabels.length;

    return labels.map(label => {
        const encoded = new Array(classes).fill(0);
        encoded[label] = 1;
        return encoded;
    });
}

export function argMax(arr) {
    return arr.reduce((maxIdx, val, idx, array) =>
        val > array[maxIdx] ? idx : maxIdx, 0);
}

export function accuracy(predictions, labels) {
    if (predictions.length !== labels.length) {
        throw new Error('Predictions and labels must have same length');
    }

    let correct = 0;
    for (let i = 0; i < predictions.length; i++) {
        const pred = Array.isArray(predictions[i]) ? argMax(predictions[i]) : predictions[i];
        const label = Array.isArray(labels[i]) ? argMax(labels[i]) : labels[i];
        if (pred === label) correct++;
    }

    return correct / predictions.length;
}

export function confusionMatrix(predictions, labels, numClasses) {
    const matrix = Array.from({ length: numClasses }, () =>
        new Array(numClasses).fill(0)
    );

    for (let i = 0; i < predictions.length; i++) {
        const pred = Array.isArray(predictions[i]) ? argMax(predictions[i]) : predictions[i];
        const label = Array.isArray(labels[i]) ? argMax(labels[i]) : labels[i];
        matrix[label][pred]++;
    }

    return matrix;
}

export function classificationReport(predictions, labels, numClasses) {
    const cm = confusionMatrix(predictions, labels, numClasses);
    const report = [];

    for (let c = 0; c < numClasses; c++) {
        const tp = cm[c][c];
        const fp = cm.reduce((sum, row, i) => i !== c ? sum + row[c] : sum, 0);
        const fn = cm[c].reduce((sum, val, i) => i !== c ? sum + val : sum, 0);

        const precision = tp / (tp + fp) || 0;
        const recall = tp / (tp + fn) || 0;
        const f1 = 2 * (precision * recall) / (precision + recall) || 0;
        const support = cm[c].reduce((a, b) => a + b, 0);

        report.push({ class: c, precision, recall, f1, support });
    }

    return report;
}
