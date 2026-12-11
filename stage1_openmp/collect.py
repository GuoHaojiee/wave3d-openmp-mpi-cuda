from __future__ import print_function
import glob, re, sys

d = (sys.argv[1] if len(sys.argv) > 1 else "results").rstrip("/")
out_txt = d + ".txt"
out_md = "table" + d[len("results"):] + ".md"

rows = []
for fn in glob.glob(d + "/*.out"):
    for line in open(fn):
        if line.startswith("Lx="):
            rows.append(line.strip())

open(out_txt, "w").write("\n".join(rows) + "\n")

data = []
for line in rows:
    d = dict(re.findall(r"(\w+)=(\S+)", line))
    L = "1" if abs(float(d["Lx"]) - 1) < 1e-6 else "pi"
    data.append((L, int(d["N"]), int(d["threads"]), float(d["time"]), d["err"]))

best = {}
for L, N, t, time, err in data:
    if (L, N, t) not in best or time < best[(L, N, t)][3]:
        best[(L, N, t)] = (L, N, t, time, err)
data = list(best.values())

base = {}
for L, N, t, time, err in data:
    if t == 1:
        base[(L, N)] = time

out = []
for Lshow in ("1", "pi"):
    out.append("\nL = %s\n" % Lshow)
    out.append("| Threads | N^3 | Time T, s | Speedup S | Error |")
    out.append("|---|---|---|---|---|")
    for L, N, t, time, err in sorted(data):
        if L == Lshow:
            s = base[(L, N)] / time if (L, N) in base else 0
            out.append("| %d | %d^3 | %.4f | %.2f | %s |" % (t, N, time, s, err))

print("\n".join(out))
open(out_md, "w").write("\n".join(out) + "\n")
