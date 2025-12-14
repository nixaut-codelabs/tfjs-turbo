import chalk from 'chalk';

export class Logger {
    constructor(verbose = false, debug = false) {
        this._verbose = verbose;
        this._debug = debug;
        this._prefix = chalk.cyan.bold('[tfjs-turbo]');
    }

    setVerbose(value) {
        this._verbose = value;
    }

    setDebug(value) {
        this._debug = value;
    }

    info(...args) {
        if (this._verbose) console.log(this._prefix, ...args);
    }

    success(...args) {
        if (this._verbose) console.log(this._prefix, chalk.green('✓'), ...args);
    }

    warn(...args) {
        console.log(this._prefix, chalk.yellow('⚠'), chalk.yellow(...args));
    }

    error(...args) {
        console.error(this._prefix, chalk.red('✗'), chalk.red(...args));
    }

    debug(...args) {
        if (this._debug) console.log(chalk.gray('[Debug]'), chalk.gray(...args));
    }

    browser(text) {
        if (!this._verbose && !this._debug) return;
        if (text.includes('DevTools') || text.includes('parser-blocking')) return;
        if (!this._debug && text.includes('powerPreference')) return;
        console.log(chalk.dim('  →'), chalk.dim(text));
    }

    metric(label, value, unit = '') {
        console.log(chalk.cyan(`  ${label}:`), chalk.white.bold(value) + chalk.gray(unit));
    }

    table(data) {
        for (const [key, value] of Object.entries(data)) {
            console.log(chalk.gray(`  ${key}:`), chalk.white(value));
        }
    }

    divider() {
        console.log(chalk.gray('─'.repeat(50)));
    }

    header(text) {
        console.log('');
        console.log(chalk.cyan.bold(`━━━ ${text} ━━━`));
    }

    banner(text) {
        console.log('');
        console.log(chalk.bgCyan.black.bold(` ${text} `));
        console.log('');
    }
}

export default Logger;
