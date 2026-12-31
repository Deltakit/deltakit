# Show available recipes when `just` is run with no arguments.
default:
    @just --list

# Run the test suite.
test:
    uv run --group test pytest

# Run static-analysis checks.
lint:
    uv run --group lint typos
    uv run --group lint ruff check
    uv run --group lint ruff format --check
    uv run --group lint pydoclint .
    uv run --group lint mypy
    uv run --group lint deptry src

# Ignored vulnerabilities. Remove each one as soon as a fix can be installed.
#
# CVE-2026-137940 (pillow): no fixed version has been released. A crafted image
# can crash programs that use pillow's ImageMath module. We do not use ImageMath,
# we only get pillow through matplotlib.
#
# CVE-2026-144963 and CVE-2026-144966 (docutils): fixed in 0.23.1, which we
# require on Python 3.13 and later. No Sphinx release for Python 3.11 or 3.12
# accepts that version. Both need a malicious documentation source file, and we
# only build the documentation using Python 3.13, so these are safe.

# Run security checks.
security:
    uv run --group security bandit .
    uv run --group security pip-audit --ignore-vuln CVE-2026-137940 --ignore-vuln CVE-2026-144963 --ignore-vuln CVE-2026-144966

# Build the HTML documentation; `just docs force` also runs every notebook.
docs mode="off":
    uv run --group docs sphinx-build -W -D nb_execution_mode={{mode}} -b html docs docs/_build/html

# Build distributions.
build:
    uv build --no-sources --all-packages

# Run the main local validation suite.
check: lint security test
