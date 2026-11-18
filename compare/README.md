# Comparisons with the Python engine

Scripts that ask goo's Python engine (this branch's `goo/`) for the numbers the Rust tests compare with. Each writes
a small text file under `out/law/` (git-ignored); a Rust test that finds no file says so and passes without it.
Run them from the repository's root with the Python environment:

```sh
PYTHONPATH=$PWD .venv/bin/python compare/dry_python.py 2 300
```

| script | writes | read by |
|---|---|---|
| `entry_python.py DT STEPS` | `entry_python_<dt>.txt`: a row of two equal liquids diffusing | `spikes/entry.rs` |
| `diffuse_python.py DT STEPS` | `python_diffuse_<dt>_<steps>.txt`: unequal, interacting liquids | goo-world's diffusion tests (2 x 20, 100, 400) |
| `dry_python.py DT STEPS` | `python_dry_<dt>.txt`: one cell of the bench paste drying | goo-world, goo-substance, the viewer once (2 x 300, 10 x 60) |
| `paste_python.py` | `python_paste_*.txt`: the whole mixing energy and its potentials | goo-law's tests |
| `substances_python.py` | `python_substances.txt`: the library's parameters, viscosities, mobilities | goo-substance's tests |
| `optics_python.py` | `python_optics.txt`: Mie efficiencies, pigments' coefficients, liquids' indices | goo-substance's tests |
| `mobility_python.py` | prints the maps' mobilities at a few compositions | nobody: how gum arabic's missing molecule was found |
| `particles_python.py N`, `particles_real_python.py N SHARE` | print what the Python does to pigment where two liquids meet | nobody: the finding in `spikes/particles.rs` |
| `cie_stand_ins.py CMF.csv D65.csv` | prints how far the camera's stand-ins are from the CIE's tables | nobody: the measurement in `goo-light/src/camera.rs` |

The last one needs local copies of the CIE's two files (CC BY-SA 4.0, not in this repository):
`https://files.cie.co.at/Publications-datasets/CIE_xyz_1931_2deg.csv` and `.../CIE_std_illum_D65.csv`, kept in
`out/cie/`, where a goo-light test also looks for them.

When the Python is gone these scripts go with it, and what they measured stays in the tests' comments and in
`docs/RUST.md`.
