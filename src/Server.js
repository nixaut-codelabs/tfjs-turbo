import { createServer } from 'http';
import { mkdirSync, writeFileSync, readFileSync, existsSync, renameSync, rmSync } from 'fs';
import { join } from 'path';
import { randomUUID } from 'crypto';

export class Server {
    constructor(logger) {
        this._server = null;
        this._port = 3000;
        this._log = logger;
        this._html = '';
        this._checkpointDir = null;
    }

    get port() {
        return this._port;
    }

    async start(port, html, options = {}) {
        const { cache = true, crossOriginIsolation = false, checkpointDir = './.tfjs-turbo-checkpoints' } = options;
        this._port = port;
        this._html = html;
        this._checkpointDir = checkpointDir;

        return new Promise((resolve, reject) => {
            const headers = {
                'Content-Type': 'text/html; charset=utf-8',
                'Cache-Control': cache ? 'max-age=3600' : 'no-store'
            };

            if (crossOriginIsolation) {
                headers['Cross-Origin-Opener-Policy'] = 'same-origin';
                headers['Cross-Origin-Embedder-Policy'] = 'credentialless';
            }

            this._server = createServer((req, res) => {
                this._handleRequest(req, res, headers);
            });

            this._server.on('error', (err) => {
                if (err.code === 'EADDRINUSE') {
                    this._port++;
                    this._log.debug(`Port ${this._port - 1} in use, trying ${this._port}`);
                    this._server.listen(this._port);
                } else {
                    reject(err);
                }
            });

            this._server.listen(this._port, () => {
                this._log.debug(`Server started on port ${this._port}`);
                resolve(this._server);
            });
        });
    }

    _handleRequest(req, res, defaultHeaders) {
        const url = new URL(req.url, `http://localhost:${this._port}`);

        if (url.pathname === '/__turbo__/checkpoint' && req.method === 'POST') {
            this._handleCheckpointSave(req, res);
        } else if (url.pathname.startsWith('/__turbo__/checkpoint/') && req.method === 'GET') {
            const filename = url.pathname.split('/').pop();
            const contentType = filename.endsWith('.json') ? 'application/json' : 'application/octet-stream';
            this._handleCheckpointLoad(res, filename, contentType);
        } else if (url.pathname === '/__turbo__/checkpoint/status' && req.method === 'GET') {
            this._handleCheckpointStatus(res);
        } else {
            res.writeHead(200, defaultHeaders);
            res.end(this._html);
        }
    }

    async _handleCheckpointSave(req, res) {
        const runId = randomUUID();
        const tmpDir = join(this._checkpointDir, '.tmp', runId);
        const finalDir = this._checkpointDir;

        try {
            mkdirSync(tmpDir, { recursive: true });
            mkdirSync(finalDir, { recursive: true });

            const chunks = [];
            for await (const chunk of req) {
                chunks.push(chunk);
            }
            const body = Buffer.concat(chunks);

            const contentType = req.headers['content-type'] || '';
            let modelJson = null;
            let weightsData = null;
            let meta = null;

            if (contentType.includes('multipart/form-data')) {
                const parsed = await this._parseMultipart(body, contentType);
                modelJson = parsed.modelJson;
                weightsData = parsed.weightsData;
                meta = parsed.meta;
            } else if (contentType.includes('application/json')) {
                const data = JSON.parse(body.toString());
                modelJson = data.modelJson;
                weightsData = data.weightsData;
                meta = data.meta;
            }

            if (!modelJson || !weightsData) {
                throw new Error('Missing model.json or weights data');
            }

            writeFileSync(join(tmpDir, 'model.json'), JSON.stringify(modelJson, null, 2));
            this._log.debug(`Checkpoint: model.json written to tmp`);

            const weightsBuffer = Buffer.isBuffer(weightsData)
                ? weightsData
                : Buffer.from(weightsData);
            writeFileSync(join(tmpDir, 'weights.bin'), weightsBuffer);
            this._log.debug(`Checkpoint: weights.bin written to tmp (${weightsBuffer.length} bytes)`);

            const oldModelPath = join(finalDir, 'model.json');
            const oldWeightsPath = join(finalDir, 'weights.bin');
            const oldMetaPath = join(finalDir, 'meta.json');

            if (existsSync(oldModelPath)) {
                rmSync(oldModelPath, { force: true });
            }
            if (existsSync(oldWeightsPath)) {
                rmSync(oldWeightsPath, { force: true });
            }
            if (existsSync(oldMetaPath)) {
                rmSync(oldMetaPath, { force: true });
            }

            renameSync(join(tmpDir, 'model.json'), join(finalDir, 'model.json'));
            renameSync(join(tmpDir, 'weights.bin'), join(finalDir, 'weights.bin'));
            this._log.debug(`Checkpoint: files moved to final location`);

            const finalMeta = {
                ...(meta || {}),
                savedAt: new Date().toISOString(),
                complete: true,
                runId
            };
            writeFileSync(join(finalDir, 'meta.json'), JSON.stringify(finalMeta, null, 2));
            this._log.debug(`Checkpoint: meta.json written (complete=true)`);

            try {
                rmSync(tmpDir, { recursive: true, force: true });
                rmSync(join(this._checkpointDir, '.tmp'), { recursive: true, force: true });
            } catch { }

            this._log.success(`Checkpoint saved atomically to ${finalDir}`);

            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({
                success: true,
                path: finalDir,
                runId,
                size: weightsBuffer.length
            }));

        } catch (err) {
            try {
                rmSync(tmpDir, { recursive: true, force: true });
            } catch { }

            this._log.warn(`Checkpoint save failed: ${err.message}`);
            res.writeHead(500, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ success: false, error: err.message }));
        }
    }

    async _parseMultipart(body, contentType) {
        const boundaryMatch = contentType.match(/boundary=(?:"([^"]+)"|([^;]+))/);
        if (!boundaryMatch) throw new Error('No boundary found');

        const boundary = '--' + (boundaryMatch[1] || boundaryMatch[2]);
        const parts = body.toString('binary').split(boundary);

        let modelJson = null;
        let weightsData = null;
        let meta = null;

        for (const part of parts) {
            if (part.includes('Content-Disposition')) {
                const nameMatch = part.match(/name="([^"]+)"/);
                const filenameMatch = part.match(/filename="([^"]+)"/);

                if (nameMatch) {
                    const name = nameMatch[1];
                    const contentStart = part.indexOf('\r\n\r\n') + 4;
                    const contentEnd = part.lastIndexOf('\r\n');
                    const content = part.slice(contentStart, contentEnd);

                    if (name === 'model.json' || filenameMatch?.[1] === 'model.json') {
                        modelJson = JSON.parse(content);
                    } else if (name === 'weights.bin' || filenameMatch?.[1] === 'weights.bin') {
                        weightsData = Buffer.from(content, 'binary');
                    } else if (name === 'meta.json' || filenameMatch?.[1] === 'meta.json') {
                        meta = JSON.parse(content);
                    }
                }
            }
        }

        return { modelJson, weightsData, meta };
    }

    _handleCheckpointLoad(res, filename, contentType) {
        const filePath = join(this._checkpointDir, filename);

        if (!existsSync(filePath)) {
            res.writeHead(404, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ error: 'Not found', file: filename }));
            return;
        }

        if (filename !== 'meta.json') {
            const metaPath = join(this._checkpointDir, 'meta.json');
            if (!existsSync(metaPath)) {
                res.writeHead(409, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ error: 'Checkpoint incomplete (no meta.json)' }));
                return;
            }

            try {
                const meta = JSON.parse(readFileSync(metaPath, 'utf8'));
                if (!meta.complete) {
                    res.writeHead(409, { 'Content-Type': 'application/json' });
                    res.end(JSON.stringify({ error: 'Checkpoint incomplete (complete=false)' }));
                    return;
                }
            } catch {
                res.writeHead(409, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ error: 'Checkpoint meta corrupted' }));
                return;
            }
        }

        const content = readFileSync(filePath);

        res.writeHead(200, {
            'Content-Type': contentType,
            'Content-Length': content.length,
            'Access-Control-Allow-Origin': '*'
        });
        res.end(content);
    }

    _handleCheckpointStatus(res) {
        const metaPath = join(this._checkpointDir, 'meta.json');

        if (!existsSync(metaPath)) {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ exists: false }));
            return;
        }

        try {
            const meta = JSON.parse(readFileSync(metaPath, 'utf8'));
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({
                exists: true,
                complete: meta.complete === true,
                ...meta
            }));
        } catch {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ exists: true, complete: false, error: 'meta corrupted' }));
        }
    }

    getCheckpointDir() {
        return this._checkpointDir;
    }

    close() {
        if (this._server) {
            this._server.close();
            this._server = null;
        }
    }
}

export default Server;
