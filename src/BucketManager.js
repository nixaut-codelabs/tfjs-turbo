/**
 * BucketManager - Shape bucket system for efficient batching
 * Supports text (token length), image (resolution), and audio (sample length)
 */

export const DEFAULT_TEXT_BUCKETS = [256, 512, 1024, 2048, 4096];
export const DEFAULT_IMAGE_BUCKETS = [[224, 224], [384, 384], [512, 512], [768, 768], [1024, 1024]];
export const DEFAULT_AUDIO_BUCKETS = [16000, 32000, 48000, 64000, 96000];

export class BucketManager {
    constructor(options = {}) {
        this.textBuckets = options.textBuckets || DEFAULT_TEXT_BUCKETS;
        this.imageBuckets = options.imageBuckets || DEFAULT_IMAGE_BUCKETS;
        this.audioBuckets = options.audioBuckets || DEFAULT_AUDIO_BUCKETS;
        this.cache = new Map();
        this.maxCachedModels = options.maxCachedModels || 4;
        this.hits = 0;
        this.misses = 0;
    }

    /**
     * Select the best bucket for text data based on token length
     * @param {number} length - Token/sequence length
     * @returns {{ bucket: number, padding: number }}
     */
    selectTextBucket(length) {
        for (const bucket of this.textBuckets) {
            if (length <= bucket) {
                return { bucket, padding: bucket - length };
            }
        }
        const maxBucket = this.textBuckets[this.textBuckets.length - 1];
        return { bucket: maxBucket, truncate: length - maxBucket };
    }

    /**
     * Select the best bucket for image data based on dimensions
     * @param {number} height 
     * @param {number} width 
     * @returns {{ bucket: [number, number], scale: number }}
     */
    selectImageBucket(height, width) {
        const maxDim = Math.max(height, width);

        for (const [bh, bw] of this.imageBuckets) {
            if (maxDim <= Math.max(bh, bw)) {
                return {
                    bucket: [bh, bw],
                    scale: Math.min(bh / height, bw / width),
                    originalSize: [height, width]
                };
            }
        }

        const lastBucket = this.imageBuckets[this.imageBuckets.length - 1];
        return {
            bucket: lastBucket,
            scale: Math.min(lastBucket[0] / height, lastBucket[1] / width),
            originalSize: [height, width]
        };
    }

    /**
     * Select the best bucket for audio data based on sample length
     * @param {number} samples - Number of audio samples
     * @returns {{ bucket: number, padding: number }}
     */
    selectAudioBucket(samples) {
        for (const bucket of this.audioBuckets) {
            if (samples <= bucket) {
                return { bucket, padding: bucket - samples };
            }
        }
        const maxBucket = this.audioBuckets[this.audioBuckets.length - 1];
        return { bucket: maxBucket, truncate: samples - maxBucket };
    }

    /**
     * Generate a cache key for model/bucket combination
     */
    getCacheKey(archId, bucketShape, backend) {
        const shapeStr = Array.isArray(bucketShape) ? bucketShape.join('x') : String(bucketShape);
        return `${archId}_${shapeStr}_${backend}`;
    }

    /**
     * Get a cached model or null if not found
     */
    getFromCache(archId, bucketShape, backend) {
        const key = this.getCacheKey(archId, bucketShape, backend);
        const cached = this.cache.get(key);

        if (cached) {
            cached.lastAccess = Date.now();
            this.hits++;
            return cached.model;
        }

        this.misses++;
        return null;
    }

    /**
     * Store a model in cache with LRU eviction
     */
    setInCache(archId, bucketShape, backend, model) {
        const key = this.getCacheKey(archId, bucketShape, backend);

        if (this.cache.size >= this.maxCachedModels) {
            this._evictOldest();
        }

        this.cache.set(key, {
            model,
            lastAccess: Date.now(),
            created: Date.now()
        });
    }

    /**
     * Evict the least recently used cache entry
     */
    _evictOldest() {
        let oldest = null;
        let oldestTime = Infinity;

        for (const [key, entry] of this.cache) {
            if (entry.lastAccess < oldestTime) {
                oldest = key;
                oldestTime = entry.lastAccess;
            }
        }

        if (oldest) {
            const entry = this.cache.get(oldest);
            if (entry.model && typeof entry.model.dispose === 'function') {
                entry.model.dispose();
            }
            this.cache.delete(oldest);
        }
    }

    /**
     * Get cache statistics
     */
    getStats() {
        return {
            size: this.cache.size,
            maxSize: this.maxCachedModels,
            hits: this.hits,
            misses: this.misses,
            hitRate: this.hits + this.misses > 0
                ? (this.hits / (this.hits + this.misses) * 100).toFixed(1) + '%'
                : '0%'
        };
    }

    /**
     * Clear all cached models
     */
    clear() {
        for (const [, entry] of this.cache) {
            if (entry.model && typeof entry.model.dispose === 'function') {
                entry.model.dispose();
            }
        }
        this.cache.clear();
        this.hits = 0;
        this.misses = 0;
    }

    /**
     * Pad sequence to target length (for text/audio)
     * @param {number[]} sequence - Input sequence
     * @param {number} targetLength - Target length
     * @param {number} padValue - Value to use for padding (default: 0)
     * @returns {{ padded: number[], mask: number[] }}
     */
    static padSequence(sequence, targetLength, padValue = 0) {
        const padded = new Array(targetLength).fill(padValue);
        const mask = new Array(targetLength).fill(0);

        const copyLength = Math.min(sequence.length, targetLength);
        for (let i = 0; i < copyLength; i++) {
            padded[i] = sequence[i];
            mask[i] = 1;
        }

        return { padded, mask };
    }

    /**
     * Truncate sequence to target length
     * @param {number[]} sequence - Input sequence
     * @param {number} targetLength - Target length
     * @returns {number[]}
     */
    static truncateSequence(sequence, targetLength) {
        return sequence.slice(0, targetLength);
    }

    /**
     * Resize image dimensions (returns new dimensions, not actual resize)
     * @param {number} height 
     * @param {number} width 
     * @param {[number, number]} targetSize - [targetH, targetW]
     * @param {string} mode - 'resize' | 'letterbox' | 'crop'
     */
    static getResizeDimensions(height, width, targetSize, mode = 'resize') {
        const [targetH, targetW] = targetSize;

        if (mode === 'resize') {
            return { newHeight: targetH, newWidth: targetW };
        }

        if (mode === 'letterbox') {
            const scale = Math.min(targetH / height, targetW / width);
            const newH = Math.round(height * scale);
            const newW = Math.round(width * scale);
            const padTop = Math.floor((targetH - newH) / 2);
            const padLeft = Math.floor((targetW - newW) / 2);

            return {
                newHeight: newH,
                newWidth: newW,
                padTop,
                padLeft,
                padBottom: targetH - newH - padTop,
                padRight: targetW - newW - padLeft
            };
        }

        if (mode === 'crop') {
            const scale = Math.max(targetH / height, targetW / width);
            const newH = Math.round(height * scale);
            const newW = Math.round(width * scale);
            const cropTop = Math.floor((newH - targetH) / 2);
            const cropLeft = Math.floor((newW - targetW) / 2);

            return {
                newHeight: targetH,
                newWidth: targetW,
                scaleHeight: newH,
                scaleWidth: newW,
                cropTop,
                cropLeft
            };
        }

        return { newHeight: targetH, newWidth: targetW };
    }
}

export default BucketManager;
