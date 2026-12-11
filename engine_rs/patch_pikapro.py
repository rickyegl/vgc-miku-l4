"""Wire the vgc-tokens encoder into a pikapro-engine checkout.

Usage: python patch_pikapro.py <pikapro-engine checkout> <vgc-tokens crate dir>

Copies the crate into crates/vgc-tokens, makes it a workspace member that
uses the workspace's own pikapro crates, adds it to pikapro-py, and adds
the observation names "tokens" to pikapro-py's observation_arg. Also adds
the search helpers in patches/: `Battle::determinize` in the core crate and
`Battle.determinize` / `Battle.encode_tokens` in the Python bindings.
Idempotent.
"""
import re
import shutil
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
src = Path(sys.argv[2]).resolve()
dst = root / "crates" / "vgc-tokens"
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("target", "Cargo.lock"))

manifest = dst / "Cargo.toml"
text = manifest.read_text()
text = re.sub(r'^(pikapro[a-z-]*) = "=0\.3\.0"$', r"\1.workspace = true", text, flags=re.M)
manifest.write_text(text)

ws = root / "Cargo.toml"
text = ws.read_text()
if '"crates/vgc-tokens"' not in text:
    text = text.replace('"crates/pikapro-py",', '"crates/pikapro-py", "crates/vgc-tokens",', 1)
    text = text.replace(
        'pikapro-rl = { path = "crates/pikapro-rl", version = "0.3.0" }',
        'pikapro-rl = { path = "crates/pikapro-rl", version = "0.3.0" }\n'
        'vgc-tokens = { path = "crates/vgc-tokens" }',
        1,
    )
ws.write_text(text)

py = root / "crates" / "pikapro-py" / "Cargo.toml"
text = py.read_text()
if "vgc-tokens" not in text:
    text = text.replace("pikapro-view.workspace = true\n", "pikapro-view.workspace = true\nvgc-tokens.workspace = true\n", 1)
py.write_text(text)

rl = root / "crates" / "pikapro-py" / "src" / "rl.rs"
text = rl.read_text()
needle = '        other => Err(err(format!("unknown observation {other:?} (names: basic)"))),'
if needle in text:
    text = text.replace(
        needle,
        '        "tokens" => Ok((\n'
        "            Observation::new(vgc_tokens::Tokens),\n"
        '            ObsInfo { kind: "tokens".into(), size: vgc_tokens::Tokens::SIZE, columns: vgc_tokens::Tokens::columns() },\n'
        "        )),\n"
        '        other => Err(err(format!("unknown observation {other:?} (names: basic, tokens)"))),',
    )
elif '"tokens" =>' not in text:
    sys.exit("observation_arg not found: the pikapro pin changed")
rl.write_text(text)

pp = root / "crates" / "pikapro-py" / "pyproject.toml"
text = pp.read_text()
text = text.replace('features = ["python", "pyo3/abi3-py310"]', 'features = ["python", "pyo3/abi3-py310"]', 1)
pp.write_text(text)
patches = Path(__file__).resolve().parent / "patches"
MARK = "vgc-miku-l4 patch"

core = root / "crates" / "pikapro" / "src" / "battle.rs"
text = core.read_text()
if MARK not in text:
    text = text.rstrip("\n") + "\n" + (patches / "determinize.rs").read_text()
core.write_text(text)

pyb = root / "crates" / "pikapro-py" / "src" / "python.rs"
text = pyb.read_text()
anchor = "    fn __copy__(&self) -> PyBattle {\n"
if MARK not in text:
    if text.count(anchor) != 1:
        sys.exit("PyBattle.__copy__ not found: the pikapro pin changed")
    text = text.replace(anchor, (patches / "py_battle_methods.rs").read_text() + "\n" + anchor, 1)
pyb.write_text(text)
print("patched", root)
