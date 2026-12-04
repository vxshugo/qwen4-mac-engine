#!/bin/sh
# The result must not depend on the number of threads: runs the check with
# 1, 3 and 8 threads, with every matrix forced through the pool, and compares
# the raw logits and layer states bit for bit.
#   threads.sh "<q4check command>" <weights.q4w> <fixture_dir>
dir=$(mktemp -d)
for n in 1 3 8; do
    Q4_THREADS=$n Q4_PAR_MIN=1 Q4_DUMP=$dir/$n.bin $1 "$2" "$3" 0.02 0.02 1 > "$dir/$n.txt" || { cat "$dir/$n.txt"; echo FAIL; exit 1; }
done
if cmp -s "$dir/1.bin" "$dir/3.bin" && cmp -s "$dir/1.bin" "$dir/8.bin"; then
    echo "threads 1, 3, 8: identical bits"; echo PASS
else
    echo "threads: results differ between thread counts"; echo FAIL; exit 1
fi
rm -rf "$dir"
