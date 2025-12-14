# tfjs-turbo Release Plan

## Version Progression

```
beta.3 (current) → beta.4 (if needed) → rc.1 → 2.0.0 stable
```

---

## beta.3 → beta.4 Trigger

Move to beta.4 **only if**:
- Critical bug found in beta.3
- API change needed (should be avoided)
- Major performance regression fixed

If beta.3 is stable after testing → skip to rc.1

---

## beta.x → rc.1 Criteria

All must be true:

1. ✅ All STABLE_CRITERIA.md tests pass
2. ✅ Resume torture test passes
3. ✅ At least 2 different machines tested
4. ✅ No critical bugs for 48 hours
5. ✅ Documentation complete

---

## rc.1 → 2.0.0 Stable Criteria

1. ✅ rc.1 runs for 1 week without critical issues
2. ✅ CI/CD green on all matrix
3. ✅ No API changes since rc.1
4. ✅ Community feedback addressed (if any)

---

## Post-Stable Roadmap (2.1.x)

| Feature | Priority | Notes |
|---------|----------|-------|
| AutoTuner | High | MVP in stable, enhanced later |
| FS/HTTP Checkpoint | Medium | Export exists, resume needs work |
| Predict model cache | Medium | `cacheMode` option |
| Mixed precision | Low | dtype strategy |
| Web Worker support | Low | Offload to worker |

---

## Emergency Hotfix Policy

If critical bug in stable:
1. Fix on `main` branch
2. Bump patch version (2.0.1)
3. Publish immediately
4. Update CHANGELOG

---

*Last updated: 2024-12-14*
