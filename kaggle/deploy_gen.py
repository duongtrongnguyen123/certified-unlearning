"""Push one of our stand-alone scripts as a 2x T4 kernel.  usage: deploy_gen.py <account> <slug> class|size '<json jobs>'"""

import sys, json, tempfile, pathlib, subprocess, shutil
from deploy import env, HERE

user, slug, kind, jobs = sys.argv[1:5]
FIX = sys.argv[5] if len(sys.argv) > 5 else "0"
J = json.loads(jobs)
A = HERE.parent / "analysis"
models = []
if kind in ("class", "lm"):
    src = (A / ("lm_people.py" if kind == "lm" else "class_unlearn.py")).read_text()
    data = [] if kind == "lm" else ["pankrzysiu/cifar10-python"]
    models = (
        [f"qwen-lm/qwen2.5/transformers/{z}b-instruct/1" for z in sorted({j[0] for j in J if j[0] != "skip"})]
        if kind == "lm"
        else []
    )
    run = f"""import subprocess, sys, os
open("/tmp/c.py", "w").write({src!r}); P = [subprocess.Popen([sys.executable, "-W", "ignore", "/tmp/c.py", str(i), "2"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), JOBS={json.dumps(J)!r})) for i in range(2)]
print([p.wait() for p in P])
"""
else:
    src = (A / "size_vs_data.py").read_text()
    data = []
    run = f"""import subprocess, sys, os, threading, queue, glob
open("/tmp/s.py", "w").write({src!r}); q = queue.Queue(); [q.put(j) for j in {J!r}]
def work(g):
    while True:
        try: j = q.get_nowait()
        except queue.Empty: return
        r = subprocess.run([sys.executable, "/tmp/s.py", *map(str, j), "cuda"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), FIX="{FIX}"), capture_output=True, text=True); print(j, "rc", r.returncode, r.stdout[-200:], r.stderr[-500:], flush=True)
T = [threading.Thread(target=work, args=(i % 2,)) for i in range(4)]; [t.start() for t in T]; [t.join() for t in T]
open("/kaggle/working/size.jsonl", "w").write("\\n".join(open(p).read() for p in sorted(glob.glob("results/size_vs_data/*.jsonl"))))
"""
t = pathlib.Path(tempfile.mkdtemp())
(t / "run.py").write_text(run)
compile(run, "run.py", "exec")
(t / "kernel-metadata.json").write_text(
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
            "dataset_sources": data,
            "competition_sources": [],
            "model_sources": models,
            "kernel_sources": [],
        }
    )
)
r = subprocess.run(["kaggle", "kernels", "push", "-p", str(t)], env=env(user), capture_output=True, text=True)
print(user, slug, (r.stdout + r.stderr).strip()[-160:].replace("\n", " "))
shutil.rmtree(t)
