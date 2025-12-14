# tfjs-turbo Stable Release Criteria

> **Target:** 2.0.0 stable  
> **Current:** 2.0.0-beta.3

All criteria MUST be met before stable release.

---

## ✅ Test Requirements

| Criterion | Status | Evidence |
|-----------|--------|----------|
| `test:all` passes | ⬜ | CI output |
| `test_stable_suite.js` passes | ⬜ | Full output log |
| `soak:wasm` (50 epoch) passes | ⬜ | Memory growth < 10MB |
| `soak:webgl` (15 epoch) passes | ⬜ | No crash |
| `soak:webgpu` (30 epoch) passes | ⬜ | No crash (skip if unavailable) |
| Resume torture test passes | ⬜ | Epoch continuity proof |
| TypeScript compilation passes | ⬜ | `bun max_test.ts` |

---

## ✅ Multi-Environment

| Criterion | Status | Evidence |
|-----------|--------|----------|
| Works on Windows | ⬜ | User's machine |
| Works on Linux | ⬜ | CI or friend test |
| Works on macOS | ⬜ | Friend test (optional) |
| Node.js 18+ | ⬜ | CI matrix |
| Node.js 20+ | ⬜ | CI matrix |
| Bun 1.0+ | ⬜ | All tests run with Bun |

---

## ✅ Documentation

| Criterion | Status | Evidence |
|-----------|--------|----------|
| README accurate | ⬜ | No "deprecated" claims |
| API_SURFACE.md complete | ⬜ | All public methods listed |
| CHANGELOG up to date | ⬜ | beta.3 entry exists |
| Troubleshooting section | ⬜ | Common issues covered |
| Security warnings | ⬜ | `run()` eval warning present |

---

## ✅ Code Quality

| Criterion | Status | Evidence |
|-----------|--------|----------|
| No TypeScript errors in types.d.ts | ⬜ | IDE clean |
| npm pack --dry-run clean | ⬜ | No test files included |
| Memory leak detector works | ⬜ | `test_memory.js` passes |
| Checkpoint/resume works | ⬜ | Resume torture test |

---

## ✅ CI/CD

| Criterion | Status | Evidence |
|-----------|--------|----------|
| GitHub Actions workflow exists | ⬜ | `.github/workflows/ci.yml` |
| CI passes on push | ⬜ | Green badge |

---

## Release Checklist

When ALL above are ✅:

1. Update `package.json` version to `2.0.0`
2. Update CHANGELOG with release date
3. Run `npm pack --dry-run` - verify clean
4. Run full test suite one more time
5. `npm publish --access public`
6. Create GitHub release tag `v2.0.0`
7. Announce!

---

*Last updated: 2024-12-14*
