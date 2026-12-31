"""Version of this archive. CHECKSUMS.txt lists the SHA-256 value of every file; the command compares them with the files on disk."""

import hashlib
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIST = "CHECKSUMS.txt"
TITLE = "Version of this archive"
SKIP = ("__pycache__", ".pytest_cache", ".git", "new", "drawn")
BINARY = (".pdf", ".png")


def digest(path):
    """SHA-256 of a file; line ends are read as \\n, so that a copy made by git on Windows gives the same value"""
    data = open(path, "rb").read()
    return hashlib.sha256(data if path.endswith(BINARY) else data.replace(b"\r\n", b"\n")).hexdigest()


def files():
    for root, folders, names in os.walk(HERE):
        folders[:] = sorted(f for f in folders if f not in SKIP and not f.startswith(".venv"))
        for f in sorted(names):
            if f != LIST and not f.endswith((".so", ".dll", ".pyc")):
                yield os.path.relpath(os.path.join(root, f), HERE).replace(os.sep, "/")


def write():
    text = "".join("%s  %s\n" % (digest(os.path.join(HERE, f)), f) for f in sorted(files()))
    open(os.path.join(HERE, LIST), "w", encoding="utf-8", newline="\n").write(text)


def main():
    listed = dict(reversed(line.split("  ", 1)) for line in open(os.path.join(HERE, LIST), encoding="utf-8").read().splitlines())
    wrong = [f for f in listed if not os.path.exists(os.path.join(HERE, f)) or digest(os.path.join(HERE, f)) != listed[f]]
    print("ddro_exact, version %s" % open(os.path.join(HERE, "VERSION")).read().strip())
    print("SHA-256 of %s: %s" % (LIST, digest(os.path.join(HERE, LIST))))
    print("%d files are listed, %d of them are missing or changed" % (len(listed), len(wrong)))
    for f in wrong[:20]:
        print("   ", f)
    return not wrong
