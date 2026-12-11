"""lm_eval entry point whose RULER QA tasks read SQuAD / HotpotQA from local files.

lm_eval's RULER `qa_*` tasks download their source data at run time; set
RULER_SQUAD_JSON (and RULER_HOTPOT_JSON) to local copies to avoid that.
Use exactly like `python -m lm_eval ...`.
"""

import json
import os
from pathlib import Path

URL_ENV = {
    "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json": "RULER_SQUAD_JSON",
    "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json": "RULER_HOTPOT_JSON",
}


def _patch():
    import lm_eval.tasks.ruler.qa_utils as qa

    original = qa.download_json

    def download_json(url):
        local = os.environ.get(URL_ENV.get(url, ""), "")
        if local and Path(local).exists():
            with open(local, encoding="utf-8") as f:
                return json.load(f)
        return original(url)

    if hasattr(qa.read_squad, "cache_clear"):
        qa.read_squad.cache_clear()
    if hasattr(qa.read_hotpotqa, "cache_clear"):
        qa.read_hotpotqa.cache_clear()
    qa.download_json = download_json


_patch()

from lm_eval.__main__ import cli_evaluate  # noqa: E402

if __name__ == "__main__":
    cli_evaluate()
