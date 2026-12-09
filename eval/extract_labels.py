"""Pull only the small label files out of the 27 GB data.zip (no images).

  python -m eval.extract_labels path/to/data.zip data_labels

Writes data_labels/ep_XXX/{state.npz, derived.npz, meta.json}.
"""
import sys, zipfile
from pathlib import Path

WANT = ("state.npz", "derived.npz", "meta.json")


def main(zip_path, out):
    out = Path(out).resolve()
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if "__MACOSX" in parts or parts[-1].startswith("._") or parts[-1] not in WANT:
                continue
            ep = next((x for x in parts if x.startswith("ep_")), None)
            if ep is None or len(parts) < 2:
                continue
            dst = (out / ep / parts[-1]).resolve()
            if out not in dst.parents:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(z.read(info))
            n += 1
    print(f"wrote {n} files to {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
