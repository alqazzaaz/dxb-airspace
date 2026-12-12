"""Read a readsb globe_history tar stream from stdin; print structure of the first few trace files."""
import gzip
import json
import sys
import tarfile

tf = tarfile.open(fileobj=sys.stdin.buffer, mode="r|")
shown = 0
names = []
for m in tf:
    names.append(m.name)
    if len(names) <= 15:
        print("member:", m.name, m.size)
    if "trace" in m.name and m.isfile() and shown < 2:
        raw = tf.extractfile(m).read()
        try:
            txt = gzip.decompress(raw)
        except OSError:
            txt = raw
        d = json.loads(txt)
        print("keys:", {k: type(v).__name__ for k, v in d.items()})
        tr = d.get("trace", [])
        print("n points:", len(tr))
        for p in tr[:3]:
            # mask identifier-like dict content
            print("  point len", len(p), [type(x).__name__ for x in p])
            print("  sample (no ids):", [x if not isinstance(x, dict) else sorted(x.keys()) for x in p])
        shown += 1
    if len(names) > 200 and shown >= 2:
        break
print("first members seen:", len(names))
