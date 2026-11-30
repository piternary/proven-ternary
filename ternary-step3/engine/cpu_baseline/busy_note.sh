#!/bin/sh
# Run a command and note what else was using the CPU just before it (other work slows CPU timings).
echo "BUSY: load $(cut -d' ' -f1 /proc/loadavg); $(ps -eo pcpu,comm --sort=-pcpu --no-headers | head -4 | tr -s ' ' | tr '\n' ';')" >&2
"$@"
