"""Push one cu_exp shard as a Kaggle 2x T4 script kernel.
usage: python deploy.py <account> <shard>
"""

import json, os, subprocess, sys, tempfile, shutil, pathlib

HERE = pathlib.Path(__file__).parent
ACCOUNTS = pathlib.Path(os.environ["KAGGLE_ACCOUNTS"])  # file with one "username token" pair per line
DATASETS = ["pankrzysiu/cifar10-python", "fedesoriano/cifar100", "oddrationale/mnist-in-csv"]


def token(user):
    for line in ACCOUNTS.read_text().splitlines():
        p = line.split()
        if len(p) == 2 and p[0] == user:
            return p[1]
    raise SystemExit(f"no active token for {user}")


def env(user):
    e = dict(
        os.environ, KAGGLE_USERNAME=user, KAGGLE_API_TOKEN=token(user), KAGGLE_CONFIG_DIR="/tmp/kaggle-none"
    )
    return e


def main():
    user, shard = sys.argv[1], sys.argv[2]
    slug = f"cu-{shard.replace('_', '-')}"
    tmp = pathlib.Path(tempfile.mkdtemp())
    src = (HERE / "cu_exp.py").read_text().replace('"__SHARD__"', json.dumps(shard))
    (tmp / "cu_exp.py").write_text(src)
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "cu_exp.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",  # RTX grant dead: Nemotron/ARC competitions closed (checked 2026-11-30)
        "dataset_sources": DATASETS
        + (
            [f"{user}/resnet18-imagenet1k-v1-tensors"]
            if shard
            in (
                "transfer",
                "wave3_stab",
                "noise_sweep_tl",
                "convex",
                "lr_tl",
                "cert_tl",
                "cert2_tl",
                "guo_tl",
                "guo2_tl",
                "lv_tl",
                "lv2_tl",
                "cap_all",
                "capvec_all",
                "proof_all",
                "sgd_tl",
                "adv_tl",
                "sc_tl",
                "sgd2_tl",
                "op_tl",
                "map_tl",
                "map_c10",
                "opseq_tl",
                "nscale_tl",
                "op_safe_tl",
                "op_rec_tl",
                "op_eps_tl",
                "hidden_tl",
                "lira_tl",
                "op_eps_c10",
                "lirahead_tl",
                "liralayer_tl",
                "lirabud_tl",
                "fresh_c10",
                "fresh_c100",
                "rtacc_tl",
                "rtacc2_tl",
                "lira_s234",
            )
            else []
        ),
        "competition_sources": [],
        "kernel_sources": [],
    }
    if len(sys.argv) > 3 and sys.argv[3] == "cpu":
        meta["enable_gpu"] = False
        meta.pop("machine_shape")
    (tmp / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    r = subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(tmp)], env=env(user), capture_output=True, text=True
    )
    print(
        user,
        shard,
        (r.stdout + r.stderr).replace("Warning: Looks like you're using an outdated", "").strip()[-300:],
    )
    shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
