# Security Policy

## Supported Versions
Only the latest commit on the `main` branch is actively supported with security updates.

## Reporting a Vulnerability
Please do **not** open a public GitHub issue for security vulnerabilities.
Instead, report vulnerabilities privately via GitHub Security Advisories (`Security > Advisories > Report a vulnerability`) or by contacting the maintainers directly.

## Credential Hygiene
- Never commit `.env` files, `secrets/` directories, Google Earth Engine service account JSON keys, or `GEE_API_KEY` values.
- Use `.env.example` as a template and configure secrets via environment variables or deployment secret stores (e.g., Render / Docker secrets).
