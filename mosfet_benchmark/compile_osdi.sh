#!/usr/bin/env bash
set -euo pipefail
source_dir=$(realpath "$1")
compiler_dir=$(realpath "$2")
export PATH="$compiler_dir:$PATH"
cd "$source_dir"
openvaf-r --version
bash openvaf-compile-va.sh --compile-model-generic
test -s ../ngspice/osdi/psp103.osdi
