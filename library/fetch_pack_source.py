"""Copy one source's converted text out of a published library pack, for sources Kiwix no longer offers.

Usage: python3 library/fetch_pack_source.py KEY [PACK_ID]      e.g. python3 library/fetch_pack_source.py wikem
Reads only the parts of the pack's zip that hold text/KEY/ (HTTP range requests), not the whole download.
Files land in library.noindex/raw/pack/KEY/ with a pack.json naming the pack; build_library.py builds the
source from them when there is no ZIM for it. PACK_ID is "lite" (default) or "full", from docs/library-packs.json.
WikEM needs this: Kiwix withdrew its ZIM on 2026-10-29 (it failed their checks) and has no replacement yet.
"""
import io
import json
import os
import shutil
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "library.noindex", "raw", "pack")


class HTTPFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, fetched in ranges as zipfile asks for them."""

    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        data = self._get(end)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)

    def _get(self, end, tries=5):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(tries):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise OSError(f"the server ignored the range request (HTTP {r.status})")
                    return r.read()
            except OSError:
                if attempt == tries - 1:
                    raise
        raise AssertionError("unreachable")


def main():
    if not 2 <= len(sys.argv) <= 3:
        sys.exit(__doc__)
    key = sys.argv[1]
    pack_id = sys.argv[2] if len(sys.argv) == 3 else "lite"
    packs = json.load(open(os.path.join(HERE, "..", "docs", "library-packs.json")))["packs"]
    pack = next((p for p in packs if p["id"] == pack_id), None)
    if not pack:
        sys.exit(f"no pack {pack_id!r} in docs/library-packs.json")
    if len(pack["parts"]) != 1:
        sys.exit(f"the {pack_id} pack is split into {len(pack['parts'])} parts; use the lite pack")
    part = pack["parts"][0]
    remote = HTTPFile(part["url"], part["bytes"])
    with zipfile.ZipFile(io.BufferedReader(remote, buffer_size=4 << 20)) as z:
        members = [m for m in z.infolist() if m.filename.startswith(f"text/{key}/") and not m.is_dir()]
        if not members:
            sys.exit(f"the {pack_id} pack ({pack['version']}) has no text/{key}/")
        dest = os.path.join(OUT, key)
        tmp = dest + ".partial"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        total = sum(m.file_size for m in members)
        print(f"copying text/{key}/ from the {pack_id} pack of {pack['version']}: "
              f"{len(members)} files, {total / 1e6:.0f} MB", flush=True)
        for m in members:
            name = os.path.basename(m.filename)
            if not name.endswith(".md") or name != os.path.basename(name.replace("\\", "/")):
                continue
            with z.open(m) as src, open(os.path.join(tmp, name), "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
            print(f"    {name}", flush=True)
    with open(os.path.join(tmp, "pack.json"), "w") as f:
        json.dump({"key": key, "pack": pack_id, "version": pack["version"], "url": part["url"]}, f)
    shutil.rmtree(dest, ignore_errors=True)
    os.rename(tmp, dest)
    print(f"done: {dest}", flush=True)


main()
