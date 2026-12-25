"""gpu_sweet/run.py on Kaggle 2x T4, selected units only.  usage: deploy_sweet.py <account> <slug> '<json [[op,size,seed],...]>'"""

import sys, json, tempfile, pathlib, subprocess, shutil
from deploy import env, HERE

user, slug, J = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
src = (HERE.parent / "gpu_sweet/run.py").read_text()
i = src.index("; J = [(o,")
j = src.index("\n", i)
src = src[:i] + "; J = [tuple(x) for x in json.loads(os.environ['UNITS'])]" + src[j:]
run = f"""import subprocess, sys, os, json
S = {src!r}; J = {J!r}; P = []
for g in range(2):
    d = f"/kaggle/working/g{{g}}"; os.makedirs(d); open(d + "/run.py", "w").write(S); P.append(subprocess.Popen([sys.executable, d + "/run.py"], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), UNITS=json.dumps(J[g::2]))))
print([p.wait() for p in P]); open("/kaggle/working/sweet.jsonl", "w").write("".join(open(f"/kaggle/working/g{{g}}/results.jsonl").read() for g in range(2) if os.path.exists(f"/kaggle/working/g{{g}}/results.jsonl")))
"""
t = pathlib.Path(tempfile.mkdtemp())
(t / "run.py").write_text(run)
compile(run, "r", "exec")
compile(src, "s", "exec")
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
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
    )
)
r = subprocess.run(["kaggle", "kernels", "push", "-p", str(t)], env=env(user), capture_output=True, text=True)
print(user, slug, "pushed" if "successfully" in r.stdout + r.stderr else (r.stdout + r.stderr)[-300:])
shutil.rmtree(t)
