## Summary
<!-- Describe what this PR changes and why. -->

## Type of Change
- [ ] Bug fix
- [ ] New feature / model upgrade
- [ ] Benchmark / evaluation update
- [ ] Documentation / CI / config

## Verification Checklist
- [ ] `python -m py_compile server/*.py server/tests/*.py` passes
- [ ] `python -m pytest -m "not live_gee" -v` passes
- [ ] `node --check client/js/app.js` passes (if `client/` was modified)
- [ ] No credentials (`secrets/`, `.env`, `GEE_API_KEY`) or large binary weights (`*.weights.h5`) are committed
