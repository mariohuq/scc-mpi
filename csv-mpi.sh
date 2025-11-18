#!/usr/bin/env bash
for f in out/std/*.txt; do
    if [ "$(tail -c1 "$f")" = "" ]; then
        cat "$f"
    fi
done
