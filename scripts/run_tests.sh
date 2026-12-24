#!/usr/bin/env bash
# The cloud-tool tests use a stand-in `optstudy` package, so core and cloud tests must be separate pytest processes.
set -e
cd "$(dirname "$0")/.."
python -m pytest tests/core -q "$@"
python -m pytest tests/cloud -q "$@"
