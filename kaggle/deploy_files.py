"""Generic: ship files to a 2x T4 kernel and start one process per env set.  deploy_files(user, slug, {name: path}, main, [env dicts], per_gpu)"""

import json, tempfile, pathlib, subprocess, shutil
from deploy import env


def deploy_files(user, slug, files, main, envs, models=(), data=()):
    F = {k: pathlib.Path(v).read_text() for k, v in files.items()}
    run = f"""import subprocess, sys, os
os.makedirs("/tmp/w", exist_ok=True)
for k, v in {F!r}.items(): open("/tmp/w/" + k, "w").write(v)
P = [subprocess.Popen([sys.executable, "/tmp/w/{main}"], env=dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", CUDA_VISIBLE_DEVICES=str(i % 2), WID=str(i), OUT="/kaggle/working", **e)) for i, e in enumerate({envs!r})]
print("exit", [p.wait() for p in P])
"""
    t = pathlib.Path(tempfile.mkdtemp())
    (t / "run.py").write_text(run)
    compile(run, "r", "exec")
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
                "dataset_sources": list(data),
                "competition_sources": [],
                "kernel_sources": [],
                "model_sources": list(models),
            }
        )
    )
    r = subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(t)], env=env(user), capture_output=True, text=True
    )
    shutil.rmtree(t)
    o = r.stdout + r.stderr
    return f"{user}/{slug} " + ("pushed" if "successfully" in o else o[-300:])
