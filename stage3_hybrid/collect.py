from __future__ import print_function
import glob, re, sys

d = (sys.argv[1] if len(sys.argv) > 1 else "results").rstrip("/")

rows = []
for fn in glob.glob(d + "/*.out"):
    for line in open(fn):
        if line.startswith("Lx="):
            rows.append(line.strip())

open(d + ".txt", "w").write("\n".join(rows) + "\n")

data = []
for line in rows:
    v = dict(re.findall(r"(\w+)=(\S+)", line))
    L = "1" if abs(float(v["Lx"]) - 1) < 1e-6 else "pi"
    data.append((L, int(v["N"]), int(v["procs"]), int(v["threads"]), float(v["time"]), v["err"], v["grid"]))

base = {}
for L, N, p, t, time, err, grid in data:
    if p == 1 and t == 1:
        base[(L, N)] = time

out = []
for Lshow in ("1", "pi"):
    out.append("\nL = %s\n" % Lshow)
    out.append("| Procs | Threads | Cores | Grid | N^3 | Time T, s | Speedup S | Error |")
    out.append("|---|---|---|---|---|---|---|---|")
    for L, N, p, t, time, err, grid in sorted(data):
        if L == Lshow:
            s = base[(L, N)] / time if (L, N) in base else 0
            out.append("| %d | %d | %d | %s | %d^3 | %.4f | %.2f | %s |" % (p, t, p * t, grid, N, time, s, err))

print("\n".join(out))
open("table" + d[len("results"):] + ".md", "w").write("\n".join(out) + "\n")
