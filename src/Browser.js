import { launch } from 'puppeteer';
import { BROWSER_ARGS, TURBO_BROWSER_ARGS, MAX_MEMORY_MB, EVENT_PREFIX } from './constants.js';
import { getEffectiveMemory } from './utils.js';

export class Browser {
    constructor(logger) {
        this._browser = null;
        this._page = null;
        this._log = logger;
        this._eventListeners = new Map();
    }

    get page() {
        return this._page;
    }

    async launch(options) {
        const args = this._buildArgs(options);

        const launchOptions = {
            headless: options.headless ? 'new' : false,
            args,
            protocolTimeout: options.protocolTimeout || 0
        };

        if (options.profileDir) {
            launchOptions.userDataDir = options.profileDir;
            this._log.debug(`Using profile directory: ${options.profileDir}`);
        }

        if (options.chromePath) {
            launchOptions.executablePath = options.chromePath;
            this._log.debug(`Using Chrome: ${options.chromePath}`);
        } else {
            this._log.debug('Using Puppeteer bundled Chromium');
        }

        this._browser = await launch(launchOptions);
        this._page = await this._browser.newPage();

        // Block unnecessary resources for RAM optimization
        await this._page.setRequestInterception(true);
        this._page.on('request', req => {
            const resourceType = req.resourceType();
            const blockedTypes = ['image', 'media', 'font', 'manifest', 'stylesheet'];

            if (blockedTypes.includes(resourceType)) {
                req.abort();
            } else {
                req.continue();
            }
        });

        this._page.on('console', msg => this._handleConsoleMessage(msg));
        this._page.on('pageerror', err => this._log.debug(`Page error: ${err.message}`));

        return this._page;
    }

    _handleConsoleMessage(msg) {
        const text = msg.text();

        if (text.startsWith(EVENT_PREFIX)) {
            const jsonStr = text.slice(EVENT_PREFIX.length);
            try {
                const event = JSON.parse(jsonStr);
                this._dispatchEvent(event);
            } catch (e) {
                this._log.debug(`Failed to parse event: ${jsonStr}`);
            }
        } else {
            this._log.browser(text);
        }
    }

    _dispatchEvent(event) {
        const listeners = this._eventListeners.get(event.type) || [];
        for (const listener of listeners) {
            try {
                listener(event);
            } catch (e) {
                this._log.warn(`Event listener error (${event.type}): ${e.message}`);
            }
        }
    }

    on(eventType, callback) {
        if (!this._eventListeners.has(eventType)) {
            this._eventListeners.set(eventType, []);
        }
        this._eventListeners.get(eventType).push(callback);
    }

    off(eventType, callback) {
        const listeners = this._eventListeners.get(eventType);
        if (listeners) {
            const index = listeners.indexOf(callback);
            if (index > -1) listeners.splice(index, 1);
        }
    }

    _buildArgs(options) {
        const args = [...BROWSER_ARGS];

        if (options.turboMode) {
            args.push(...TURBO_BROWSER_ARGS);
            this._log.debug('Turbo mode enabled (aggressive GPU flags)');
        }

        const effectiveMemory = getEffectiveMemory(options.memory);
        const cappedMemory = Math.min(effectiveMemory, MAX_MEMORY_MB);
        args.push(`--js-flags=--max-old-space-size=${cappedMemory}`);

        if (options.powerPreference === 'low-power') {
            args.push('--battery-saver-mode');
        }

        if (options.browserArgs && options.browserArgs.length > 0) {
            args.push(...options.browserArgs);
        }

        return args;
    }

    async navigate(url, timeout) {
        await this._page.goto(url, {
            waitUntil: 'networkidle0',
            timeout
        });
    }

    async waitForTF(timeout) {
        await this._page.waitForFunction(() => typeof window.tf !== 'undefined', { timeout });
    }

    async evaluate(fn, ...args) {
        return this._page.evaluate(fn, ...args);
    }

    async close() {
        if (this._browser) {
            this._eventListeners.clear();
            await this._browser.close().catch(() => { });
            this._browser = null;
            this._page = null;
        }
    }
}

export default Browser;
