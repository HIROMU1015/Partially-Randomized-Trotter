#!/bin/sh
# Set the interpreter at installation, before computing the launcher digest.
set -eu
python=@INTERPRETER@
if [ "$1" = --check-imports ]; then
    shift
    exec "$python" "$@" --minimal-session --check-imports
fi
exec "$python" "$@" --minimal-session
