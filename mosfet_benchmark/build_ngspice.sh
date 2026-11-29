#!/usr/bin/env bash
set -euo pipefail
archive=$(realpath "$1")
prefix=$(realpath -m "$2")
build_dir=$(mktemp -d)
tar -xzf "$archive" -C "$build_dir" --strip-components=1
cd "$build_dir"
./autogen.sh
./configure --prefix="$prefix" --enable-osdi --enable-klu --with-x=no --with-readline=yes
make -j 8
make install
"$prefix/bin/ngspice" --version
