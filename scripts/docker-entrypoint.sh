#!/usr/bin/env sh
set -eu

if [ "$#" -eq 0 ]; then
    if command -v kanam-ui >/dev/null 2>&1; then
        exec kanam-ui --server --host 0.0.0.0 --port 8080 --timeout 0
    fi
    exec kanam --help
fi

case "$1" in
    generate|export|stats|metrics)
        exec kanam "$@"
        ;;
    -*)
        if command -v kanam-ui >/dev/null 2>&1; then
            exec kanam-ui --server --host 0.0.0.0 --timeout 0 "$@"
        fi
        exec kanam "$@"
        ;;
    *)
        exec "$@"
        ;;
esac
