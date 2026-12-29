#!/bin/bash
# Build the compiled engine and install it into the package directory atomically (a running process keeps its old mapping).
set -e; cd "$(dirname "$0")"; export PATH=$HOME/.cargo/bin:$PATH
cargo build --release 2>&1 | grep -E "^error|^warning: unused|Finished" || true
SO=../phylograft/_core.cpython-312-x86_64-linux-gnu.so; cp target/release/libphylograft_core.so $SO.tmp && mv -f $SO.tmp $SO && echo "installed $SO"
