"""Iteratively resolve lerobot's import chain on Windows.

Strategy: repeatedly try importing ACTPolicy; when it fails with
ModuleNotFoundError, install that module from a PyPI mirror and retry.
Stops after N rounds or on a non-ModuleNotFound error.

NOTE: the former "copy pure-python packages from the WSL venv" path was
removed on 2026-11-24 when WSL was unregistered; every package now comes
from the mirror.
"""
import importlib
import os
import re
import sys
import urllib.parse
import urllib.request
import zipfile

REPO = r"D:\model\fabPM\ecm2027_sim_track"
SITE = os.path.abspath(os.path.join(os.path.dirname(sys.executable),
                                    "..", "Lib", "site-packages"))
MIRRORS = ["https://mirrors.cloud.tencent.com/pypi/simple",
           "https://pypi.org/simple"]
TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"

sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "policy"))

os.environ["TMP"] = r"D:\model\fabPM\piptmp"
os.environ["TEMP"] = r"D:\model\fabPM\piptmp"


def try_import():
    """Return (ok, missing_module_name, tb_text)."""
    import traceback
    for mod in [k for k in list(sys.modules)
                if k.startswith(("lerobot", "draccus"))]:
        del sys.modules[mod]
    try:
        import transformers.utils as _tfu
        if not hasattr(_tfu, "torch_compilable_check"):
            _tfu.torch_compilable_check = lambda f, *a, **k: f
        from lerobot.policies.act.modeling_act import ACTPolicy  # noqa: F401
        return True, None, ""
    except ModuleNotFoundError as exc:
        return False, exc.name, traceback.format_exc()
    except Exception:
        return False, None, traceback.format_exc()


def ver_tuple(v):
    nums = re.findall(r"\d+", v)
    return tuple(int(x) for x in nums[:4]) if nums else (0,)


def good_tag(name):
    return any(name.endswith(t) for t in (
        f"-{TAG}-{TAG}-win_amd64.whl",
        f"-{TAG}-abi3-win_amd64.whl",
        f"-{TAG}-none-win_amd64.whl",
        "-py3-none-any.whl",
        "-py2.py3-none-any.whl",
    ))


def install_from_mirror(pkg_norm):
    for base in MIRRORS:
        try:
            index_url = f"{base}/{pkg_norm.replace('_', '-')}/"
            req = urllib.request.Request(index_url,
                                         headers={"User-Agent": "pip/26.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                html = r.read().decode("utf-8", "ignore")
            best, best_key = None, None
            for href, name in re.findall(r'href="([^"]+)"[^>]*>([^<]+)</a>', html):
                name = name.strip()
                if not name.endswith(".whl") or not good_tag(name):
                    continue
                m = re.match(rf"^{re.escape(pkg_norm)}-(.+?)-(cp|py)", name)
                if not m:
                    continue
                v = m.group(1)
                if re.search(r"(rc|a|b|dev)\d*$", v, re.I):
                    continue
                k = ver_tuple(v)
                if best_key is None or k > best_key:
                    best_key, best = k, (name, href)
            if not best:
                continue
            name, href = best
            url = urllib.parse.urljoin(index_url, href)
            tmp = os.path.join(r"D:\model\fabPM\piptmp", name)
            os.makedirs(os.path.dirname(tmp), exist_ok=True)
            req = urllib.request.Request(url, headers={"User-Agent": "pip/26.0"})
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            with zipfile.ZipFile(tmp) as z:
                z.extractall(SITE)
            os.remove(tmp)
            return True, name
        except Exception as exc:
            print(f"    [{base.split('/')[2]}] {type(exc).__name__}", flush=True)
    return False, None


def main(max_rounds=30):
    for rnd in range(1, max_rounds + 1):
        ok, missing, tb = try_import()
        if ok:
            print(f"\n[SUCCESS] ACTPolicy importable after {rnd-1} fix(es)",
                  flush=True)
            return 0
        if missing is None:
            print(f"\n[STOP] non-import error at round {rnd}:", flush=True)
            print(tb[-2000:], flush=True)
            return 1

        print(f"[round {rnd}] missing: {missing}", flush=True)
        # a missing submodule (e.g. safetensors._safetensors_rust) means the
        # TOP-LEVEL package is broken/mismatched -> reinstall the root package.
        root = missing.split(".")[0]
        pkg = root.replace("_", "-")

        ok2, whl = install_from_mirror(pkg)
        if ok2:
            print(f"    installed {whl}", flush=True)
            importlib.invalidate_caches()
            continue

        print(f"[FAIL] could not satisfy {missing}", flush=True)
        return 1

    print("[FAIL] exceeded max rounds", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
