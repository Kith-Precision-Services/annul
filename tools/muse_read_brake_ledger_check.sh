#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 KPS / Annul Contributors
#
# Checks the read brake's arithmetic against THE REAL SOURCE TEXT, with no GPU and no build
# of the serve. It cuts ReadShareLedger and the two chunk/round helpers straight out of
# serve/include/kps/serve/read_share_ledger.hpp (shared by annul_muse_serve and annul_nemochonk_serve),
# compiles them, and runs the assertions. Nothing is retyped, so the test cannot drift away
# from the code it is testing.
#
#   tools/muse_read_brake_ledger_check.sh            # from the repo root
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=serve/include/kps/serve/read_share_ledger.hpp
if [ ! -f "$SRC" ]; then
  SRC=serve/src/annul_muse_serve.cpp
fi
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

# The span from kWarmShortPrefillTokens to the end of ReadShareLedger, found by name so a
# later edit that moves it does not quietly test the wrong lines.
FROM=$(grep -n 'kWarmShortPrefillTokens = ' "$SRC" | head -1 | cut -d: -f1)
TO=$(awk -v f="$FROM" 'NR>f && /^struct ReadShareLedger \{/{inside=1} inside && /^\};/{print NR; exit}' "$SRC")
[ -n "${TO:-}" ] || { echo "could not find ReadShareLedger in $SRC" >&2; exit 1; }
sed -n "${FROM},${TO}p" "$SRC" > "$WORK/real_ledger.inc"
echo "extracted $SRC lines ${FROM}-${TO} ($(wc -l < "$WORK/real_ledger.inc") lines)"

cp tools/muse_read_brake_ledger_test.cpp "$WORK/"
c++ -std=c++20 -O1 -I "$WORK" -o "$WORK/ledger_test" "$WORK/muse_read_brake_ledger_test.cpp"
"$WORK/ledger_test"
