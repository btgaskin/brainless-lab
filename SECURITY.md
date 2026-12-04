# Security Policy

## Supported versions

Security fixes apply to the maintained Python and Quadrants implementation.
Historical Julia releases (tag `julia-v0.3-final` and earlier) are archived for
reproduction only and do not receive security updates.

| Version | Supported |
| --- | --- |
| `0.4.x` (Python and Quadrants) | Yes |
| `< 0.4` (archived Julia) | No |

## Reporting a vulnerability

Do not report security vulnerabilities in public GitHub issues or pull requests.

Report suspected vulnerabilities privately through GitHub Security Advisories:
https://github.com/btgaskin/brainless-lab/security/advisories/new

Include:

- the affected version or commit hash;
- the affected component (package, CLI, record loader, report generator or site build);
- minimal reproduction steps;
- the expected security impact.

Maintainers aim to acknowledge private reports within seven days and coordinate
remediation before public disclosure.

## Scope

In-scope reports include arbitrary code execution when loading untrusted plans or
records, path traversal during record or report export, and critical vulnerabilities
in direct dependencies declared in `pyproject.toml`.

Scientific or numerical bugs without a security impact should be reported through
the standard Bug Report issue template.
