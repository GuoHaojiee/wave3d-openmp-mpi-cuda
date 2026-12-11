from __future__ import print_function
import glob, re, sys

d = (sys.argv[1] if len(sys.argv) > 1 else "results").rstrip("/")

rows = []
for fn in glob.glob(d + "/*.out"):
    for line in open(fn):
        if line.startswith("Lx="):
            rows.append(line.strip())

open(d + ".txt", "w").write("\n".join(rows) + "\n")

best = {}
for line in rows:
    v = dict(re.findall(r"(\w+)=(\S+)", line))
    L = "1" if abs(float(v["Lx"]) - 1) < 1e-6 else "pi"
    key = (L, int(v["N"]), int(v["procs"]), int(v["nodes"]), int(v.get("overlap", 0)))
    t = float(v["time"])
    if key not in best or t < best[key][0]:
        best[key] = (t, float(v["comp"]), float(v["exch"]), v["err"], v["grid"])

out = []
for Lshow in ("1", "pi"):
    out.append("\nL = %s\n" % Lshow)
    out.append("| GPUs | Nodes | Grid | N^3 | T (no overlap), s | Compute, s | Exchange, s | T (overlap), s | Speedup S | Error |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    keys = sorted(set(k[:4] for k in best if k[0] == Lshow), key=lambda k: (k[1], k[2], k[3]))
    for L, N, p, nodes in keys:
        a = best.get((L, N, p, nodes, 0))
        o = best.get((L, N, p, nodes, 1))
        base = best.get((L, N, 1, 1, 1))
        s = base[0] / o[0] if base and o else 0
        out.append("| %d | %d | %s | %d^3 | %s | %s | %s | %s | %.2f | %s |" % (
            p, nodes, (a or o)[4], N,
            "%.4f" % a[0] if a else "-", "%.4f" % a[1] if a else "-", "%.4f" % a[2] if a else "-",
            "%.4f" % o[0] if o else "-", s, (a or o)[3]))

print("\n".join(out))
open("table" + d[len("results"):] + ".md", "w").write("\n".join(out) + "\n")
