# kisim

`kisim.py` is a single-file simulation framework with no project knowledge. It:

1. exports a `.kicad_sch` to a SPICE netlist with `kicad-cli` (or takes a plain
   ngspice netlist),
2. edits the netlist (instance parameters, source waveforms, regex substitutions),
3. runs `ngspice -b`, and
4. hands the results back as numpy arrays addressed by the schematic's own net
   and device names, e.g. `r.v("+12V")`, `r.i("V1")`, `r.p("Q2")`,
   `r.at("i(v1)", 0.1)`.

It also carries test-case and worst-case helpers (`Case`, `run_cases`,
`corners`, `tol`, `Wave`, `stim`, `worst`) and caches runs keyed on the
generated netlist.

**The module docstring in `kisim.py` is the full API reference.**

## Install

Needs `ngspice` and, for `.kicad_sch` inputs only, `kicad-cli`.

**Nix**

```sh
nix develop github:vaaino/kisim            # shell with python+kisim, ngspice, kicad-cli
nix develop github:vaaino/kisim#netlist    # same without KiCad (much smaller)
```

From another flake:

```nix
inputs.kisim.url = "github:vaaino/kisim";
# pkgs = import nixpkgs { inherit system; overlays = [ kisim.overlays.default ]; };
# python3.withPackages (ps: [ ps.kisim ])
```

**micromamba**: `micromamba create -n kicad_work -f environment.yml`

## Usage

```python
from kisim import KiSim

sim = KiSim("my_sim.kicad_sch", tran="10u 400m")
r = sim.run()                       # -> results/run.cir + run.raw (cached)
print(r.v("+12V")[-1], r.i("V1").max())
r.plot(["+12V", "i(V1)", "Q2:power"])
```

`save=[...]`, `power=[...]` and `currents=` control what gets
probed. This is worth using for models with large amounts of nodes.

## Example

`examples/` contains a small example of `kisim` usage.

```sh
nix develop .#netlist -c python examples/rc_lp.py
```
