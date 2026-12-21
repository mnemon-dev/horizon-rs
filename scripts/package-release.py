#!/usr/bin/env python3
"""Deterministic cross-platform release packager for mnemon-horizon.

Produces archives matching the exact flat-root extraction contract required by
mneko/scripts/mnemon-release/main.go and mnemon/.goreleaser.yml:
  - darwin / linux: mnemon-horizon_<version>_<os>_<arch>.tar.gz
      flat root entry `mnemon-horizon` (mode 0755, TypeReg, no `./` prefix)
  - windows:        mnemon-horizon_<version>_windows_<arch>.zip
      flat root entry `mnemon-horizon.exe` (ZIP_DEFLATED, no `./` prefix)
  - bundled docs & licenses:
      LICENSE, LICENSE.v8, LICENSE.memory-agent, README.md,
      docs/*.md stripped to archive root, and docs/zh/*.md under zh/*.md.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
from pathlib import Path
import sys
import tarfile
import zipfile

BINARY_BASE = "mnemon-horizon"
VALID_OS = ("darwin", "linux", "windows")
VALID_ARCH = ("amd64", "arm64")
MAX_ARCHIVE_BYTES = 64 << 20  # Matches mneko io.LimitReader(..., 64<<20)
ZIP_FIXED_DATETIME = (1980, 1, 1, 0, 0, 0)

ROOT_DOC_FILES = (
    "LICENSE",
    "LICENSE.v8",
    "LICENSE.memory-agent",
    "README.md",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_entries(repo_root: Path, binary_path: Path, target_os: str) -> tuple[str, list[tuple[str, bytes, int]]]:
    exe_name = f"{BINARY_BASE}.exe" if target_os == "windows" else BINARY_BASE
    if not binary_path.is_file():
        raise FileNotFoundError(f"Binary not found: {binary_path}")
    binary_bytes = binary_path.read_bytes()
    if not binary_bytes:
        raise ValueError(f"Binary is empty: {binary_path}")

    entries: list[tuple[str, bytes, int]] = [(exe_name, binary_bytes, 0o755)]
    seen = {exe_name}

    doc_entries: list[tuple[str, bytes, int]] = []
    for rel in ROOT_DOC_FILES:
        src = repo_root / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required root file missing: {src}")
        doc_entries.append((rel, src.read_bytes(), 0o644))
        seen.add(rel)

    docs_dir = repo_root / "docs"
    en_guides = sorted(docs_dir.glob("*.md"), key=lambda p: p.name)
    if not en_guides:
        raise FileNotFoundError(f"No markdown guides found in {docs_dir}")
    for guide in en_guides:
        arcname = guide.name
        if arcname in seen:
            raise ValueError(f"Duplicate archive entry at root: {arcname}")
        seen.add(arcname)
        doc_entries.append((arcname, guide.read_bytes(), 0o644))

    zh_dir = docs_dir / "zh"
    zh_guides = sorted(zh_dir.glob("*.md"), key=lambda p: p.name)
    if not zh_guides:
        raise FileNotFoundError(f"No translated markdown guides found in {zh_dir}")
    for guide in zh_guides:
        arcname = f"zh/{guide.name}"
        if arcname in seen:
            raise ValueError(f"Duplicate archive entry: {arcname}")
        seen.add(arcname)
        doc_entries.append((arcname, guide.read_bytes(), 0o644))

    doc_entries.sort(key=lambda item: item[0])
    entries.extend(doc_entries)
    return exe_name, entries


def write_deterministic_targz(archive_path: Path, entries: list[tuple[str, bytes, int]]) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with archive_path.open("wb") as raw_out:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, compresslevel=9, mtime=0) as gz_out:
            with tarfile.open(mode="w", fileobj=gz_out, format=tarfile.USTAR_FORMAT) as tf:
                for arcname, data, mode in entries:
                    info = tarfile.TarInfo(name=arcname)
                    info.size = len(data)
                    info.mtime = 0
                    info.mode = mode
                    info.type = tarfile.REGTYPE
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    tf.addfile(info, io.BytesIO(data))


def write_deterministic_zip(archive_path: Path, entries: list[tuple[str, bytes, int]]) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, data, mode in entries:
            info = zipfile.ZipInfo(filename=arcname, date_time=ZIP_FIXED_DATETIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # Unix permissions in high 16 bits
            info.external_attr = ((0o100000 | mode) & 0xFFFF) << 16
            zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


def verify_archive(
    archive_path: Path,
    target_os: str,
    exe_name: str,
    expected_entries: list[tuple[str, bytes, int]],
) -> str:
    raw_archive = archive_path.read_bytes()
    if not raw_archive:
        raise AssertionError(f"Generated archive is empty: {archive_path}")
    if len(raw_archive) > MAX_ARCHIVE_BYTES:
        raise AssertionError(
            f"Archive {archive_path.name} ({len(raw_archive)} bytes) exceeds mneko 64 MiB limit"
        )

    expected_map = {name: (sha256_bytes(data), mode) for name, data, mode in expected_entries}
    expected_exe_digest, _ = expected_map[exe_name]

    if target_os == "windows":
        if archive_path.suffix != ".zip":
            raise AssertionError(f"Windows archive must end with .zip: {archive_path}")
        with zipfile.ZipFile(io.BytesIO(raw_archive), mode="r") as zf:
            names = zf.namelist()
            for n in names:
                if n.startswith("./") or "\\" in n or n.startswith("/"):
                    raise AssertionError(f"Non-flat or non-POSIX zip entry name: {n!r}")
            if sorted(names) != sorted(expected_map.keys()):
                raise AssertionError(
                    f"Zip entry mismatch: got {sorted(names)}, expected {sorted(expected_map.keys())}"
                )
            # Exact mneko main.go contract: z.Open("mnemon-horizon.exe")
            with zf.open(exe_name, "r") as exe_reader:
                extracted_exe = exe_reader.read()
            if sha256_bytes(extracted_exe) != expected_exe_digest:
                raise AssertionError("Extracted zip executable SHA-256 mismatch")
            for n, (exp_hash, _) in expected_map.items():
                if sha256_bytes(zf.read(n)) != exp_hash:
                    raise AssertionError(f"Zip member content mismatch for {n}")
    else:
        if not archive_path.name.endswith(".tar.gz"):
            raise AssertionError(f"Unix archive must end with .tar.gz: {archive_path}")
        with tarfile.open(fileobj=io.BytesIO(raw_archive), mode="r:gz") as tf:
            members = tf.getmembers()
            names = [m.name for m in members]
            for m in members:
                if m.name.startswith("./") or "\\" in m.name or m.name.startswith("/"):
                    raise AssertionError(f"Non-flat tar entry name: {m.name!r}")
                if not m.isfile() or m.type != tarfile.REGTYPE:
                    raise AssertionError(f"Tar entry {m.name!r} is not TypeReg (got {m.type!r})")
            if sorted(names) != sorted(expected_map.keys()):
                raise AssertionError(
                    f"Tar entry mismatch: got {sorted(names)}, expected {sorted(expected_map.keys())}"
                )
            # Exact mneko main.go contract: h.Name == exe && h.Typeflag == tar.TypeReg
            matched_exe = None
            for m in members:
                if m.name == exe_name and m.type == tarfile.REGTYPE:
                    if (m.mode & 0o777) != 0o755:
                        raise AssertionError(f"Executable tar mode must be 0755, got {oct(m.mode)}")
                    fobj = tf.extractfile(m)
                    assert fobj is not None
                    matched_exe = fobj.read()
                    break
            if matched_exe is None:
                raise AssertionError(f"Executable {exe_name!r} not found at flat tar root")
            if sha256_bytes(matched_exe) != expected_exe_digest:
                raise AssertionError("Extracted tar executable SHA-256 mismatch")
            for m in members:
                fobj = tf.extractfile(m)
                assert fobj is not None
                exp_hash, exp_mode = expected_map[m.name]
                if (m.mode & 0o777) != exp_mode:
                    raise AssertionError(
                        f"Tar member {m.name} mode mismatch: got {oct(m.mode)}, expected {oct(exp_mode)}"
                    )
                if sha256_bytes(fobj.read()) != exp_hash:
                    raise AssertionError(f"Tar member content mismatch for {m.name}")

    return sha256_bytes(raw_archive)


def main() -> int:
    parser = argparse.ArgumentParser(description="Package mnemon-horizon release archive.")
    parser.add_argument("--version", required=True, help="Release version (e.g. 1.0.0)")
    parser.add_argument("--os", required=True, choices=VALID_OS, dest="target_os", help="Target OS")
    parser.add_argument("--arch", required=True, choices=VALID_ARCH, help="Target architecture")
    parser.add_argument("--binary", required=True, type=Path, help="Path to built binary")
    parser.add_argument("--out-dir", default=Path("dist"), type=Path, help="Output directory")
    parser.add_argument(
        "--repo-root",
        default=Path(__file__).resolve().parents[1],
        type=Path,
        help="Path to horizon-rs repository root",
    )
    args = parser.parse_args()

    version = args.version.strip()
    if version.startswith("v"):
        version = version[1:]
    if not version:
        raise ValueError("Version must not be empty")

    repo_root = args.repo_root.resolve()
    binary_path = args.binary.resolve()
    out_dir = args.out_dir.resolve()

    ext = ".zip" if args.target_os == "windows" else ".tar.gz"
    archive_name = f"{BINARY_BASE}_{version}_{args.target_os}_{args.arch}{ext}"
    archive_path = out_dir / archive_name

    exe_name, entries = collect_entries(repo_root, binary_path, args.target_os)
    if args.target_os == "windows":
        write_deterministic_zip(archive_path, entries)
    else:
        write_deterministic_targz(archive_path, entries)

    digest = verify_archive(archive_path, args.target_os, exe_name, entries)
    print(f"{digest}  {archive_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
