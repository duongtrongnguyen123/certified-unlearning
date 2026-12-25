"""Push analysis/modarith_big.py as a 2x T4 kernel running a queue of configs.  usage: deploy_big.py <account> <slug> "<size seed op lr>;..." """

import sys, json, tempfile, pathlib, subprocess, shutil
from deploy import env, HERE

user, slug = sys.argv[1], sys.argv[2]
jobs = [j.split() for j in sys.argv[3].split(";")]
src = (HERE.parent / "analysis/modarith_big.py").read_text()
run = f"""import subprocess, sys, threading, queue, glob, os
SRC = {src!r}
JOBS = {jobs!r}
open("/tmp/big.py", "w").write(SRC); q = queue.Queue(); [q.put(j) for j in JOBS]
def work(g):
    while True:
        try: s, sd, op, lr = q.get_nowait()
        except queue.Empty: return
        r = subprocess.run([sys.executable, "/tmp/big.py", s, sd, op, "cuda", lr], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)), capture_output=True, text=True)
        print(s, sd, op, lr, "rc", r.returncode, r.stdout[-400:], r.stderr[-600:], flush=True)
T = [threading.Thread(target=work, args=(i % 2,)) for i in range(4)]; [t.start() for t in T]; [t.join() for t in T]
with open("/kaggle/working/big.jsonl", "w") as f:
    for p in sorted(glob.glob("results/modarith_big/*.jsonl")): f.write(open(p).read() + "\\n")
"""
tmp = pathlib.Path(tempfile.mkdtemp())
(tmp / "run.py").write_text(run)
compile(run, "run.py", "exec")
(tmp / "kernel-metadata.json").write_text(
    json.dumps(
        {
            "id": f"{user}/{slug}",
            "title": slug,
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": False,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
    )
)
r = subprocess.run(
    ["kaggle", "kernels", "push", "-p", str(tmp)], env=env(user), capture_output=True, text=True
)
print((r.stdout + r.stderr).strip()[-250:])
shutil.rmtree(tmp)
