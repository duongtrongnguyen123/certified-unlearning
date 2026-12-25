"""push.py <main.py> <slug prefix> <wave file> '[[account, [sizes], [cfg list per process]], ...]'"""

import sys, json
import os

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
sys.path.insert(0, H + "kaggle")
from deploy_files import deploy_files
from concurrent.futures import ThreadPoolExecutor

main, pre, wave, plan = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
import glob, os

DS = dict(
    bank="sssonnn/banking77",
    minilm="shinomoriaoshi/sentencetransformersallminilml6v2",
    bge="peilwang/bge-small-en",
    news="rmisra/news-category-dataset",
    books="jealousleopard/goodreadsbooks",
    cifar="pankrzysiu/cifar10-python",
    imdb="lakshmi25npathi/imdb-dataset-of-50k-movie-reviews",
)
F = {os.path.basename(f): f for f in glob.glob(H + "lmloop/r*.py")}
F["items.py"] = H + "lmloop/items.py"
F["lm_people.py"] = H + "analysis/lm_people.py"


def go(a):
    i, (u, sizes, cfgs) = a
    return deploy_files(
        u,
        f"{pre}-{i}",
        F,
        main,
        [dict(CFG=json.dumps(c)) for c in cfgs],
        [f"qwen-lm/qwen2.5/transformers/{s}b-instruct/1" for s in sizes if s not in DS],
        [DS[s] for s in sizes if s in DS],
    )


with ThreadPoolExecutor(5) as ex:
    R = list(ex.map(go, enumerate(plan)))
print("\n".join(R))
open(H + "kaggle/" + wave, "w").write(" ".join(r.split()[0] for r in R if r.endswith("pushed")))
