/**
 * Examples Runner - CI-Ready Test Suite
 * 
 * Features:
 * - FAIL-FAST: Stops immediately on first failure
 * - Separate process for each example
 * - Reports backend fallback situations
 * - Exit code != 0 on any failure
 * 
 * Usage: bun examples/run_all.js
 */

import { spawn } from 'child_process';
import { readdirSync } from 'fs';
import { join, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const startTime = Date.now();

// ANSI colors
const GREEN = '\x1b[32m';
const RED = '\x1b[31m';
const YELLOW = '\x1b[33m';
const CYAN = '\x1b[36m';
const RESET = '\x1b[0m';
const BOLD = '\x1b[1m';

console.log('');
console.log(`${BOLD}╔═══════════════════════════════════════════════════════════════╗${RESET}`);
console.log(`${BOLD}║           tfjs-turbo EXAMPLES TEST SUITE                      ║${RESET}`);
console.log(`${BOLD}║         CI-Ready • Fail-Fast • Comprehensive                   ║${RESET}`);
console.log(`${BOLD}╚═══════════════════════════════════════════════════════════════╝${RESET}`);
console.log('');

// Get all example files sorted (exclude run_all.js)
const examples = readdirSync(__dirname)
    .filter(f => f.endsWith('.js') && f !== 'run_all.js')
    .sort();

console.log(`📋 Found ${examples.length} examples to run (FAIL-FAST mode)\n`);

const results = [];
let detectedBackend = null;
let fallbackUsed = false;

/**
 * Run a single example in a separate process
 */
async function runExample(filename) {
    return new Promise((resolve) => {
        const exampleStart = Date.now();
        const proc = spawn('bun', [join(__dirname, filename)], {
            stdio: ['ignore', 'pipe', 'pipe'],
            cwd: join(__dirname, '..')
        });

        let stdout = '';
        let stderr = '';

        proc.stdout.on('data', (data) => {
            const text = data.toString();
            stdout += text;
            process.stdout.write(text);

            // Detect backend from output
            const backendMatch = text.match(/Backend: (\w+)/);
            if (backendMatch && !detectedBackend) {
                detectedBackend = backendMatch[1];
            }

            // Detect fallback
            if (text.includes('fallback') || text.includes('Fallback')) {
                fallbackUsed = true;
            }
        });

        proc.stderr.on('data', (data) => {
            const text = data.toString();
            stderr += text;

            // Filter Windows powerPreference warning (log but don't fail)
            if (text.includes('powerPreference')) {
                console.log(`${YELLOW}   ⚠ powerPreference warning (ignored on Windows)${RESET}`);
            } else {
                process.stderr.write(text);
            }
        });

        proc.on('close', (code) => {
            resolve({
                name: filename,
                passed: code === 0,
                exitCode: code,
                duration: Date.now() - exampleStart,
                stdout,
                stderr
            });
        });

        proc.on('error', (err) => {
            resolve({
                name: filename,
                passed: false,
                exitCode: -1,
                duration: Date.now() - exampleStart,
                error: err.message
            });
        });
    });
}

/**
 * Print final summary
 */
function printSummary(results, failed) {
    const totalTime = ((Date.now() - startTime) / 1000).toFixed(1);

    console.log('\n');
    console.log(`${BOLD}╔═══════════════════════════════════════════════════════════════╗${RESET}`);
    console.log(`${BOLD}║                    FINAL RESULTS                              ║${RESET}`);
    console.log(`${BOLD}╠═══════════════════════════════════════════════════════════════╣${RESET}`);

    for (const r of results) {
        const status = r.passed ? `${GREEN}✓${RESET}` : `${RED}✗${RESET}`;
        const duration = (r.duration / 1000).toFixed(1) + 's';
        const name = r.name.padEnd(35);
        console.log(`║  ${status} ${name} ${duration.padStart(8)} ║`);
    }

    console.log(`${BOLD}╠═══════════════════════════════════════════════════════════════╣${RESET}`);

    const passedCount = results.filter(r => r.passed).length;
    const failedCount = results.filter(r => !r.passed).length;

    console.log(`║  ${BOLD}Total:${RESET} ${GREEN}${passedCount} passed${RESET}, ${failedCount > 0 ? RED : ''}${failedCount} failed${RESET}`.padEnd(75) + '║');
    console.log(`║  ${BOLD}Time:${RESET} ${totalTime}s`.padEnd(66) + '║');

    if (detectedBackend) {
        const backendInfo = fallbackUsed
            ? `${detectedBackend} (fallback used)`
            : detectedBackend;
        console.log(`║  ${BOLD}Backend:${RESET} ${backendInfo}`.padEnd(66) + '║');
    }

    console.log(`${BOLD}╚═══════════════════════════════════════════════════════════════╝${RESET}`);
    console.log('');

    if (failed) {
        console.log(`${RED}${BOLD}❌ TEST SUITE FAILED${RESET}`);
        console.log(`${RED}   First failure: ${failed.name}${RESET}`);
        if (failed.stderr) {
            console.log(`${RED}   Error: ${failed.stderr.slice(0, 200)}${RESET}`);
        }
    } else {
        console.log(`${GREEN}${BOLD}✅ ALL EXAMPLES PASSED${RESET}`);
    }
    console.log('');
}

/**
 * Main runner - FAIL-FAST
 */
async function main() {
    let failedExample = null;

    for (const example of examples) {
        console.log(`\n${'─'.repeat(65)}`);
        console.log(`${CYAN}📄 Running: ${example}${RESET}`);
        console.log('─'.repeat(65) + '\n');

        const result = await runExample(example);
        results.push(result);

        if (!result.passed) {
            // FAIL-FAST: Stop immediately on first failure
            failedExample = result;
            console.log(`\n${RED}${BOLD}⛔ FAIL-FAST: Stopping on first failure${RESET}`);
            break;
        }
    }

    printSummary(results, failedExample);

    // Exit with appropriate code for CI
    process.exit(failedExample ? 1 : 0);
}

main().catch(err => {
    console.error(`${RED}Runner crashed: ${err.message}${RESET}`);
    process.exit(1);
});
