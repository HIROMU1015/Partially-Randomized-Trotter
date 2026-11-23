"""Archive completed and adopted H8 Q3 details without changing the result."""

import argparse
import fcntl
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile


ROUTE = "h8_df28_scoped_q3"
METHODS = {"FULL_PF", "TRUNCATED_PF", "PR_DF"}
ADOPTED = {"MODEL_BOUND_MEETS_ADOPTED_THRESHOLD", "MODEL_BOUND_EXCEEDS_ADOPTED_THRESHOLD", "INCONCLUSIVE"}


def read(path):
    return json.loads(path.read_bytes())


def adopted_details(run):
    owner = read(run / "PLAN.json")["owner"]
    with (run / "PROGRESS.jsonl").open() as log:
        seen = set()
        for line in log:
            try:
                row = json.loads(line)
                method, job_id = row.get("method"), row.get("job")
                if (row.get("event") != "ADOPT" or row.get("status") not in ADOPTED
                        or method not in METHODS or not isinstance(job_id, str)
                        or re.fullmatch(r"[a-f0-9]{20}", job_id) is None or job_id in seen):
                    continue
                job = run / "jobs" / method / job_id
                if job.resolve() != job:
                    continue
                raw = job / "H6_RESULT.json"
                if raw.is_symlink() or not raw.is_file():
                    continue
                request, outcome, exited = [read(job / n) for n in
                    ("REQUEST.json", "OUTCOME.json", "PROCESS_RETURN.json")]
                route = request["route"]
                if (request["method"] == method and request["request_id"] == outcome["request_id"] == job_id
                        and request["configuration_id"] == row["configuration"] == outcome["identity"]["configuration_id"]
                        and route["kind"] == outcome["route"] == ROUTE and route["scope_owner"] == owner
                        and outcome["status"] == row["status"] and exited["returncode"] == 0
                        and exited["signal"] is None and outcome["identity"]["contract_matches"] is True):
                    seen.add(job_id)
                    yield raw
            except (OSError, ValueError, KeyError, TypeError):
                # A concurrent append may leave an incomplete final line.
                continue


def digest(path, opener=open):
    with opener(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def archive_detail(raw):
    archive = raw.with_suffix(".json.xz")
    record = raw.with_suffix(".archive.json")
    if archive.is_symlink() or record.is_symlink():
        return False
    original = file_identity(raw)
    original_hash = digest(raw)
    allocated = raw.stat().st_blocks
    if not archive.exists():
        with NamedTemporaryFile(dir=raw.parent, prefix=".h8-q3-", suffix=".xz", delete=False) as sample:
            stage = Path(sample.name)
        try:
            with raw.open("rb") as source, lzma.open(stage, "wb", preset=1) as stream:
                shutil.copyfileobj(source, stream, length=1024**2)
            if stage.stat().st_blocks >= allocated:
                return False
            if digest(stage, lzma.open) != original_hash:
                raise ValueError("Compressed Q3 result failed the byte identity check")
            with stage.open("rb") as saved:
                os.fsync(saved.fileno())
            os.link(stage, archive)
        finally:
            stage.unlink(missing_ok=True)
    if archive.stat().st_blocks >= allocated:
        return False
    if digest(archive, lzma.open) != original_hash or file_identity(raw) != original:
        raise ValueError("Archived Q3 result differs from the completed result")
    evidence = dict(archive=archive.name, uncompressed_file=raw.name,
                    uncompressed_bytes=original[2], sha256=original_hash)
    if record.exists():
        if read(record) != evidence:
            raise ValueError("Existing Q3 archive receipt differs")
    else:
        with NamedTemporaryFile(mode="w", dir=raw.parent, prefix=".h8-q3-receipt-", delete=False) as output:
            receipt = Path(output.name)
            try:
                json.dump(evidence, output, sort_keys=True)
                output.write("\n")
                output.flush()
                os.fsync(output.fileno())
                os.link(receipt, record)
            finally:
                receipt.unlink(missing_ok=True)
    directory = os.open(raw.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
        raw.unlink()
        os.fsync(directory)
    finally:
        os.close(directory)
    return (allocated - archive.stat().st_blocks - record.stat().st_blocks) * 512


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("controller_src", type=Path)
    parser.add_argument("reclaim_start", type=int)
    parser.add_argument("reclaim_target", type=int)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--continue-reclaim", action="store_true")
    args = parser.parse_args()
    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(0)
    sys.path.insert(0, str(args.controller_src))
    from trottertracks.rpe_worker_storage import _used_bytes

    allocation = args.directory.resolve(strict=True)
    run = allocation / "run"
    start, target = args.reclaim_start, args.reclaim_target
    candidates = list(adopted_details(run))
    used = _used_bytes([str(allocation)])
    result = dict(eligible=len(candidates), before_bytes=used, used_bytes=used, archived=0,
                  reclaim_start_bytes=start, reclaim_target_bytes=target, errors=0)
    if not args.check and (used >= start or args.continue_reclaim and used > target) and candidates:
        with (run / ".h8-q3-archive.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Limit work per pass and recheck physical usage after the batch.
            remaining = used
            for raw in candidates[:32]:
                try:
                    saved = archive_detail(raw)
                    if saved:
                        result["archived"] += 1
                        remaining -= saved
                    if remaining <= target:
                        break
                except (OSError, ValueError, lzma.LZMAError):
                    result["errors"] += 1
            result["used_bytes"] = _used_bytes([str(allocation)])
    print(json.dumps(result))


if __name__ == "__main__":
    main()
