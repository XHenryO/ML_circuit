"""Pack a standalone Step 4A directory with frozen reference decks and CSV schemas."""

import argparse
import hashlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

DEMO = Path(__file__).resolve().parents[1]
SCRIPT = DEMO.parent / "Inverse-main/script"
sys.path.insert(0, str(SCRIPT))
import inverse_step4a as driver


def package(run):
    manifest = run / "spectre_candidate_manifest.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    metadata = json.loads((run / "run_metadata.json").read_text(encoding="utf8"))
    if digest != metadata["manifest_sha256"] or metadata["run_id"] != run.name:
        raise ValueError("Run identity mismatch")
    destination = run / "linux_step4a.zip"
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        temp = Path(tmp)
        frozen = temp / manifest.name
        frozen.write_bytes(manifest.read_bytes())
        (temp / "manifest.sha256").write_text(digest+"\n", encoding="ascii")
        for top in metadata["train_pool"]:
            design = DEMO / "dataset_4abc" / top / "design.json"
            (temp / (top+".json")).write_bytes(design.read_bytes())
        prefix = "step4a_" + run.name + "/Inverse-main/"
        scripts = {"inverse_step4a.py"}
        with zipfile.ZipFile(temp / destination.name, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for stem in driver.STEMS:
                context, _ = driver.prepare(stem, frozen, True)
                scripts.update(context.code_hashes())
                scripts.add("run_" + stem + "_inverse_step4a.sh")
                reference = context.reference
                relative = prefix + reference.relative_to(SCRIPT.parent).as_posix() + "/"
                for file in context.spec["reference_sha256"]:
                    archive.write(reference / file, relative + file)
                # BatchDriver reads only the production column order. Ship headers alone.
                for table in driver.base.TABLES:
                    name = "data/" + table + ".csv"
                    with (reference/name).open("rb") as source:
                        archive.writestr(relative+name, source.readline())
            for name in sorted(scripts):
                archive.write(SCRIPT / name, prefix+"script/"+name)
            for path in sorted(temp.glob("*.json")) + [temp/"manifest.sha256"]:
                archive.write(path, prefix+"script/step4a_inputs/"+path.name)
        (temp / destination.name).replace(destination)
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    package(parser.parse_args().run.resolve())

