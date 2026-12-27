#!/usr/bin/env python3
"""Download pinned Diffusers snapshots on Atlas (stdlib only, no GPU)."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import re
import time
from urllib.parse import quote
from urllib.request import Request, urlopen


ORIGIN = "https://www.modelscope.cn"
REPOS = {
    "LongCat-Image": "meituan-longcat/LongCat-Image",
    "MOSS-Image-Base": "OpenMOSS/MOSS-Image-Base",
    "SANA1.5_1.6B_1024px_diffusers": "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
}
ROOT = "/sharefiles4/denghaobo/models/AttnDragFrontier"
CHUNK = 4 * 1024**2


def api(repo, suffix):
    with urlopen(f"{ORIGIN}/api/v1/models/{repo}/{suffix}", timeout=30) as response:
        return json.load(response)["Data"]


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def selected(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unexpected repository path: {name}")
    if len(path.parts) == 1:
        return name in {"model_index.json", "LICENSE", "README.md", "pipeline_moss_image.py"}
    return path.parts[0] in {
        "scheduler", "text_encoder", "text_processor", "tokenizer", "transformer", "vae"
    } and path.suffix in {".json", ".jinja", ".model", ".txt", ".safetensors", ".py"}


def snapshot(folder, repo, verify_only):
    path = folder / "source-manifest.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if verify_only:
        raise FileNotFoundError(path)
    branches = api(repo, "revisions")["RevisionMap"]["Branches"]
    revision = next(branch["Sha"] for branch in branches if branch["Revision"] == "master")
    files = [
        {"path": f["Path"], "size": f["Size"], "sha256": f.get("Sha256", "")}
        for f in api(repo, f"repo/files?Revision={revision}&Recursive=true")["Files"]
        if f["Type"] == "blob" and selected(f["Path"])
    ]
    if not any(f["path"] == "model_index.json" for f in files) or not any(
        f["path"].endswith(".safetensors") for f in files
    ):
        raise ValueError(f"No Diffusers snapshot for {repo}@{revision}")
    value = {"origin": ORIGIN, "repo": repo, "revision": revision, "files": files}
    save_json(path, value)
    return value


def check(path, entry):
    if path.stat().st_size != entry["size"]:
        raise ValueError(f"Size mismatch: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    expected = entry["sha256"]
    if expected and digest != expected.lower():
        raise ValueError(f"SHA256 mismatch: {path}")
    return digest


def fetch(folder, manifest, entry, verify_only):
    path = folder / entry["path"]
    if path.exists() or verify_only:
        return check(path, entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    url = f"{ORIGIN}/models/{manifest['repo']}/resolve/{manifest['revision']}/{quote(entry['path'])}"
    for attempt in range(6):
        try:
            offset = temp.stat().st_size if temp.exists() else 0
            if offset > entry["size"]:
                temp.unlink()
                offset = 0
            if offset < entry["size"]:
                headers = {"Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                with urlopen(Request(url, headers=headers), timeout=45) as response:
                    end = entry["size"]
                    if response.status == 206:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                             response.headers.get("Content-Range", ""))
                        if not match or int(match[1]) != offset or int(match[3]) != end:
                            raise ValueError("Unexpected Content-Range")
                        end = int(match[2]) + 1
                        if not offset < end <= entry["size"]:
                            raise ValueError("Invalid range end")
                    elif response.status == 200:
                        offset = 0  # Server ignored Range: restart, do not append.
                    else:
                        raise ValueError(f"Unexpected status {response.status}")
                    with temp.open("ab" if offset else "wb") as stream:
                        while block := response.read(CHUNK):
                            offset += len(block)
                            if offset > end:
                                raise ValueError("Response longer than advertised")
                            stream.write(block)
                        if offset != entry["size"]:
                            raise ValueError(f"Partial response: {offset}/{entry['size']}")
            try:
                digest = check(temp, entry)
            except ValueError:
                temp.unlink()
                raise
            temp.replace(path)
            print(f"OK {folder.name}/{entry['path']} ({entry['size']:,} bytes)", flush=True)
            return digest
        except (OSError, ValueError, EOFError, HTTPException) as exc:
            if attempt == 5:
                raise
            print(f"RETRY {folder.name}/{entry['path']}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(min(2 ** attempt, 16))


def verify_layout(folder, files):
    paths = {f["path"] for f in files}
    index = json.loads((folder / "model_index.json").read_text(encoding="utf-8"))
    for key, value in index.items():
        if not key.startswith("_") and isinstance(value, list) and value[0] is not None:
            if not any(path.startswith(f"{key}/") for path in paths):
                raise ValueError(f"Missing component: {key}")
    tensors = {}
    for name in paths:
        if name.endswith(".safetensors"):
            with (folder / name).open("rb") as stream:
                header_size = int.from_bytes(stream.read(8), "little")
                if not 0 < header_size < 100_000_000:
                    raise ValueError(f"Invalid safetensors header: {name}")
                header = json.loads(stream.read(header_size))
            header.pop("__metadata__", None)
            payload = max(t["data_offsets"][1] for t in header.values())
            if 8 + header_size + payload != (folder / name).stat().st_size:
                raise ValueError(f"Invalid safetensors payload length: {name}")
            tensors[name] = header.keys()
    for name in paths:
        if name.endswith(".safetensors.index.json"):
            index = json.loads((folder / name).read_text(encoding="utf-8"))
            for key, shard in index["weight_map"].items():
                if key not in tensors.get((Path(name).parent / shard).as_posix(), ()):
                    raise ValueError(f"{name}: tensor {key} missing from {shard}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(ROOT))
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("models", nargs="*", metavar="MODEL")
    args = parser.parse_args()
    models = args.models or list(REPOS)
    if any(model not in REPOS for model in models):
        parser.error(f"Known models: {', '.join(REPOS)}")
    work = {}
    failed = False
    for name in dict.fromkeys(models):
        folder = args.root / name
        try:
            if not args.verify_only:
                folder.mkdir(parents=True, exist_ok=True)
            manifest = snapshot(folder, REPOS[name], args.verify_only)
            size = sum(f["size"] for f in manifest["files"])
            print(f"SNAPSHOT {name}@{manifest['revision']} {size:,} bytes", flush=True)
            work[name] = (folder, manifest, {})
        except Exception as exc:
            failed = True
            print(f"FAIL {name}: {exc}", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        # Round-robin large files so a slow repository does not delay the other models.
        queues = {name: sorted(manifest["files"], key=lambda f: f["size"]) for
                  name, (_, manifest, _) in work.items()}
        futures = {}
        while any(queues.values()):
            for name, queue in queues.items():
                if queue:
                    entry = queue.pop()
                    folder, manifest, _ = work[name]
                    task = executor.submit(fetch, folder, manifest, entry, args.verify_only)
                    futures[task] = (name, entry["path"])
        for task in as_completed(futures):
            name, path = futures[task]
            try:
                work[name][2][path] = task.result()
            except Exception as exc:
                failed = True
                print(f"FAIL {name}/{path}: {exc}", flush=True)
    for name, (folder, manifest, hashes) in work.items():
        if len(hashes) != len(manifest["files"]):
            continue
        try:
            verify_layout(folder, manifest["files"])
            if not args.verify_only:
                save_json(folder / "verified-sha256.json", hashes)
            print(f"VERIFIED {name}: {len(hashes)} files", flush=True)
        except Exception as exc:
            failed = True
            print(f"FAIL {name}: {exc}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
