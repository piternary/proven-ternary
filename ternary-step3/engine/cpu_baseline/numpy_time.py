"""Same numpy CPU timing as eng_board.py (token 1, best of 5), to be run inside quiet_run.sh. Prints one JSON line."""
import json, time, numpy as np
R, K, T = map(int, open("data/shape.txt").read().split())
w = np.fromfile("data/w.i8", np.int8).reshape(R, K)
x = np.fromfile("data/x.i8", np.int8).reshape(T, K)[1]
y = np.fromfile("data/y.i32", np.int32).reshape(T, R)[1]
Wf, xf, Wi, xi = w.astype(np.float32), x.astype(np.float32), w.astype(np.int32), x.astype(np.int32)
def best(f, n=5):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return min(ts)
f32, i32 = best(lambda: Wf @ xf), best(lambda: Wi @ xi, 3)
print(json.dumps(dict(float32_blas_us=round(f32 * 1e6, 1), int32_us=round(i32 * 1e6, 1),
                      float32_exact=bool(np.array_equal((Wf @ xf).astype(np.int64), y)))))
