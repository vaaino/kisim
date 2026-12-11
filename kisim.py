"""kisim: run a KiCad schematic or a plain ngspice netlist in ngspice from Python and read
signals by name.

Single file. Needs: ngspice, numpy, spicelib; kicad-cli for .kicad_sch inputs.

    from kisim import KiSim

    sim = KiSim("buck.kicad_sch", tran="10u 400m")      # path relative to the calling script
    sim = KiSim("rc_lp.cir", tran="1u 2m")                   # .cir/.spice/.net: the file is the netlist
    r = sim.run()                                            # or sim.run(params={"X1": {"DELAY": "250m"}})
    r = sim.run(subs={r"^V1 .*$": "V1 +24V GND DC 30"}, tag="v30")   # regex edits of netlist lines
    r = sim.run(sources={"V1": pwl((0, 0), (1e-3, 24))}, tag="ramp")  # replace a source's value
    KiSim(..., save=["+24V", "/GATE", "i(V1)"])                # only keep these signals (KiCad names)
    r.v("+24V"), r.v("Net-(Q2-D)"), r.v("Net-(D1-A)", "+24V")  # KiCad net names; 2nd arg = reference node
    r.i("V1"), r.i("Q2", "d"), r["v(x1.n12)"], r.find("q7")  # currents (pins of subckts) / raw names / search
    KiSim(..., power=["Q2", "R1"]).run().p("Q2")             # device power, W (must be requested)
    r.at("i(v1)", 0.1), r.window(0.015, 0.03)                 # value at a time / slice in time
    r.soa(MOSFET_SOA, d="+24V", s="/SW", dev="Q1")   # V_DS/I_D trajectory on SOA curves
    run_cases(sim, [Case("ov", sources={...}, analyses=[peak], limits={...})])  # test cases, see Case
    Wave(8).ramp(12, 1e-3).hold(2e-3).ramp(20, 0.5e-3)       # piecewise stimulus, str() -> PWL
    Case("x", **stim(piece_a, piece_b))                       # merge reusable scenario pieces
    run_cases(sim, corners(case, {"R1": tol("10k", .01), "X1.VREF": ["1.2", "1.3"]}))  # WCA corners

Failed runs ("Timestep too small"): KiSim.run() raises SimError; e.partial is a Result with every
point up to the failure (file results/<tag>.fail.raw), e.t_fail / e.node say when and where.
    r.changing()                 # signals moving most in the last 200 points
    r.snapshot()                 # every signal's value at the last point (or at a time)
    run_cases(sim, cases)        # failed cases: report + <name>_fail.png (zoom on the failure)
    run_cases(sim, cases, debug=True)   # re-run failures with ALL nodes saved, then open the prompt
    debug(e.partial)             # ptpython prompt: ls() p() d() z() zf() top() last() at(), r, np, plt
    python kisim.py results/x.fail.raw  # the same prompt on any raw file

AC (small-signal) analysis: give ac= (put "AC 1" on the stimulus source):

    sim = KiSim("amp.kicad_sch", ac="dec 50 1m 10Meg", compat="psa")
    r = sim.run(sources={"V1": "DC 0 AC 1"})                   # or sim.run(ac="lin 100 0.1 10")
    r.f, r.v("OUT")                                           # frequency (Hz), complex node voltages
    H = r.tf("OUT", "IN", ref="AGND")                         # complex transfer v(OUT)/v(IN)
    T = r.loop("y", "x")                                      # loop gain -v(y)/v(x) as python-control FRD
    r.bode([("gain", H)], file="bode.png")                    # |H| in dB and phase in degrees

Signal names: ngspice lower-cases everything and keeps KiCad's net names
(e.g. "Net-(Q2-D)" -> "v(net-_q2-d_)"; KiCad's SPICE export swaps "(" ")" for "_").
Plain netlists keep their own node names.
Subcircuit internals are "v(x1.n12)" style. r.names lists all of them.
Saving: by default ngspice keeps every node voltage and every voltage-source
current. save=[...] keeps only the listed signals: KiCad net names ("+12V",
"/EN", "Net-(Q2-D)") become v(...); entries with a "(" ("i(V1)",
"v(x1.n12)") pass through. Use it for big vendor models, where thousands of
internal nodes make huge, slow raw files.
Currents: currents=True adds '.probe alli', giving every device terminal
current, e.g. "i(r1)", "i(xq2:d)". Off by default: it inserts a 0 V probe
source in every device terminal (bigger matrix, and it has broken convergence
of marginal models); turn it on only when you need device pin currents.
Power: ngspice-47 ignores
'.probe allp', so power is probed per device: power=["Q2"] -> "xq2:power".
KiCad prefixes subcircuit instances with X in the netlist (Q2 -> XQ2); the
helpers accept the schematic reference and resolve that.
"""
from __future__ import annotations

import inspect
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from spicelib import RawRead


def pwl(*points) -> str:
    """PWL source value from (time_s, value) pairs: pwl((0, 0), (1e-3, 5))."""
    return "PWL(" + " ".join(f"{t:g} {v:g}" for t, v in points) + ")"


class SimError(RuntimeError):
    """ngspice run failed. .log: ngspice output tail. .partial: Result with every point up to
    the failure (None if nothing was written), .raw: its file (<tag>.fail.raw). .t_fail: last
    simulated time (s). .node: the node/device ngspice blamed. Explore with debug(e.partial)."""

    def __init__(self, log: str, partial: "Result | None" = None, raw: Path | None = None):
        super().__init__(f"ngspice failed:\n{log}")
        self.log, self.partial, self.raw = log, partial, raw
        self.t_fail = float(partial.t[-1]) if partial is not None and partial.t is not None and len(partial.t) else None
        m = re.search(r"trouble with (?:node )?\"?([^\"\n]+)\"?", log)
        self.node = m.group(1).strip() if m else None


class KiSim:
    def __init__(self, schematic, tran: str = "10u 100m", options: str = "method=gear reltol=1e-4",
                 extra: list[str] | None = None, currents: bool = False, power: list[str] | None = None,
                 workdir=None, ngspice: str = "ngspice", compat: str | None = None,
                 save: list[str] | None = None, ac: str | None = None):
        """schematic: .kicad_sch path, or a plain ngspice netlist (.cir/.spice/.net) used as-is.
        Relative paths resolve against the calling script.
        tran: '.tran' arguments. ac: '.ac' arguments (e.g. "dec 50 1m 10Meg"); when given, runs
        do an AC analysis. options: '.options' line contents. extra: raw netlist lines
        to add (e.g. '.ic', '.param'). currents: also save all device terminal currents
        ('.probe alli', off by default). save: only keep these signals (KiCad net names
        or raw ngspice names like "i(V1)"); default keeps all node voltages.
        power: schematic references whose dissipated power to save.
        workdir: where run.cir/run.raw go (default: results/).
        compat: ngspice compatibility mode, e.g. "psa" for PSpice vendor models (TI)."""
        caller = Path(inspect.stack()[1].filename)
        # notebook cells have a temporary file name: resolve against the cwd
        base = caller.resolve().parent if caller.is_file() else Path.cwd()
        self.sch = (base / schematic).resolve()
        self.plain = self.sch.suffix.lower() in (".cir", ".spice", ".net")
        self.tran, self.options, self.extra, self.ngspice = tran, options, extra or [], ngspice
        self.ac = ac
        self.compat = ["-D", f"ngbehavior={compat}"] if compat else []
        self.currents, self.power, self.save = currents, power or [], save or []
        self.workdir = Path(workdir) if workdir else self.sch.parent / "results"
        self.workdir.mkdir(parents=True, exist_ok=True)

    def netlist(self, params: dict | None = None, tag: str = "run", subs: dict | None = None,
                sources: dict | None = None, tran: str | None = None, ac: str | None = None,
                save_all: bool = False) -> Path:
        """Get the netlist (KiCad export, or the plain file as-is), apply parameter overrides, source values
        (sources={"V1": "PWL(...)"}: everything after the two nodes is replaced) and regex
        substitutions (subs={pattern: replacement}, multiline), add the analysis: '.ac' if ac
        (or self.ac and no tran for this run) is set, else '.tran'."""
        cir = self.workdir / f"{tag}.cir"
        if self.plain:
            lines = self.sch.read_text().splitlines()
        else:
            subprocess.run(["kicad-cli", "sch", "export", "netlist", "--format", "spice", "-o", cir, self.sch],
                           check=True, capture_output=True)
            lines = cir.read_text().splitlines()
        def find(ref):                                   # schematic ref -> netlist line (Q2 may be XQ2)
            for i, l in enumerate(lines):
                if l.split()[:1] and l.split()[0].upper() in (ref.upper(), "X" + ref.upper()):
                    return i
            raise KeyError(f"{ref} not in netlist")
        for ref, kv in (params or {}).items():          # {"X1": {"DELAY": "250m"}} -> edit/append KEY=VAL
            idx = find(ref)
            for k, val in kv.items():
                line, n = re.subn(rf"\b{k}=\S+", f"{k}={val}", lines[idx], flags=re.I)
                lines[idx] = line if n else f"{line} {k}={val}"
        for ref, val in (sources or {}).items():         # "V4 +5V GND DC 5" -> "V4 +5V GND <val>"
            idx = find(ref)
            lines[idx] = " ".join(lines[idx].split()[:3] + [str(val)])   # str(): Wave -> PWL
        if subs:
            text = "\n".join(lines)
            for pat, rep in subs.items():
                text, n = re.subn(pat, rep, text, flags=re.M)
                if not n:
                    raise ValueError(f"subs pattern {pat!r} matched nothing")
            lines = text.splitlines()
        ends = [i for i, l in enumerate(lines) if l.strip().lower() == ".end"]
        end = ends[-1] if ends else len(lines)
        probes = [".save all", ".probe alli"] if self.currents else []
        if self.save and not save_all:                   # KiCad names -> v(node); raw names pass through
            probes += [".save " + " ".join(n.lower() if "(" in n else f"v({Result.node(n)})" for n in self.save)]
        probes += [f".probe p({lines[find(ref)].split()[0]})" for ref in self.power]
        ac = ac or (None if tran else self.ac)
        analysis = f".ac {ac}" if ac else f".tran {tran or self.tran}"
        lines[end:end] = [f".options {self.options}", *probes, *self.extra, analysis]
        cir.write_text("\n".join(lines) + "\n")
        return cir

    def run(self, params: dict | None = None, tag: str = "run", cache: bool = True,
            subs: dict | None = None, sources: dict | None = None, tran: str | None = None,
            ac: str | None = None, save_all: bool = False) -> "Result":
        """Simulate and return a Result. With cache=True an unchanged netlist reuses its cached .raw.
        params/subs/sources: see netlist(). tran: '.tran' for this run only (default: self.tran).
        ac: '.ac' for this run only (default: self.ac); the Result then holds complex phasors.
        save_all: ignore save=[...] for this run and keep every node (incl. subcircuit internals).
        A failed run raises SimError; its .partial holds the waveforms up to the failure."""
        cir, raw = self.workdir / f"{tag}.cir", self.workdir / f"{tag}.raw"
        old = cir.read_text() if cir.exists() else None
        self.netlist(params, tag, subs, sources, tran, ac, save_all)
        if not (cache and raw.exists() and old == cir.read_text()):
            tmp = raw.with_suffix(".raw.tmp")          # only a finished run becomes the cached .raw
            raw.unlink(missing_ok=True)
            env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "1")}
            # one thread per run: as fast as ngspice's OpenMP threads on these circuits, and
            # parallel case runs (run_cases) get one CPU each
            p = subprocess.run([self.ngspice, *self.compat, "-b", "-r", tmp, cir], capture_output=True,
                               text=True, env=env)
            if p.returncode or not tmp.exists():
                log, fail, partial = f"{p.stdout[-2000:]}{p.stderr[-2000:]}", raw.with_suffix(".fail.raw"), None
                if tmp.exists():                       # ngspice writes points as it goes: keep them
                    tmp.replace(fail)
                    try:
                        partial = Result(fail)
                        if partial.t is None or len(partial.t) < 2:
                            partial = None
                    except Exception:
                        partial = None
                raise SimError(log, partial, fail if partial is not None else None)
            tmp.replace(raw)
        return Result(raw)


class Result:
    """Simulation results. Transient: real waveforms aligned with .t (seconds).
    AC: complex phasors aligned with .f (Hz); .t is None and .ac is True."""

    def __init__(self, raw: Path):
        self.raw = RawRead(raw, verbose=False)
        self.names = self.raw.get_trace_names()
        self.ac = "frequency" in self.names and "time" not in self.names
        self.f = np.real(self.raw.get_trace("frequency").get_wave()) if self.ac else None
        self.t = None if self.ac else self["time"]

    def __getitem__(self, name: str) -> np.ndarray:
        key = name.lower()
        if key not in self.names:
            raise KeyError(f"{name!r} not found; try .find({name.split('(')[-1].strip(')')!r})")
        w = self.raw.get_trace(key).get_wave()
        return np.asarray(w) if self.ac else np.real(w)

    def tf(self, out: str, inp: str, ref: str | None = None) -> np.ndarray:
        """AC transfer function v(out)/v(inp) (KiCad net names), both relative to ref if given."""
        return self.v(out, ref) / self.v(inp, ref)

    def loop(self, y: str, x: str, name: str = "T"):
        """Loop gain from a Middlebrook voltage injection, as a python-control FRD object.
        Put a series source "DC 0 AC 1" inside the loop; x = node on the injected side (towards
        the high-impedance input), y = node on the returning side. T(jw) = -v(y)/v(x).
        Then use python-control directly, e.g.:
            T = r.loop("Net-(U1-REF)", "/REF_INJ")
            control.stability_margins(T)      # gm, pm (deg), sm, w180, wc, wsm  (rad/s)
            control.nyquist_plot(T); control.bode_plot(T)"""
        import control
        # a name is required: python-control 0.10 bode_plot() fails on unnamed systems
        return control.frd(-self.v(y) / self.v(x), 2 * np.pi * self.f, name=name)

    def bode(self, rows, title: str | None = None, file=None, xlim=None, show: bool = False):
        """AC plot: magnitude (dB) on top, phase (deg) below, log frequency axis. rows: entries
        as for plot() (net names, raw names, (label, complex array) tuples, e.g. ("G", r.tf(...))).
        Returns (fig, axes)."""
        import matplotlib.pyplot as plt
        rows = rows if isinstance(rows, list) else [rows]
        fig, (am, ap) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
        for spec in rows:
            label, y = self._curve(spec)
            am.semilogx(self.f, 20 * np.log10(np.abs(y)), label=label)
            ap.semilogx(self.f, np.degrees(np.unwrap(np.angle(y))), label=label)
        am.set_ylabel("magnitude (dB)"); ap.set_ylabel("phase (deg)"); ap.set_xlabel("frequency (Hz)")
        for a in (am, ap):
            a.grid(alpha=0.3, which="both")
        if any(isinstance(s, (str, tuple)) for s in rows):
            am.legend(fontsize=8)
        if xlim:
            ap.set_xlim(*xlim)
        if title:
            am.set_title(title)
        fig.tight_layout()
        if file:
            fig.savefig(file, dpi=110)
        if show:
            plt.show()
        return fig, (am, ap)

    @staticmethod
    def node(net: str) -> str:
        """KiCad net name -> ngspice node name."""
        return re.sub(r"[() ]", "_", net.lower())  # '/Sheet name/LABEL' keeps its slashes

    def v(self, net: str, ref: str | None = None) -> np.ndarray:
        """Voltage of a KiCad net (or ngspice node), optionally relative to another net."""
        vv = self[f"v({self.node(net)})"]
        return vv - self.v(ref) if ref else vv

    def _dev(self, ref: str, fmt: str) -> np.ndarray:
        for name in (ref.lower(), "x" + ref.lower()):     # Q2 is XQ2 in the netlist
            if fmt.format(name) in self.names:
                return self[fmt.format(name)]
        raise KeyError(f"{fmt.format(ref.lower())!r} not found; try .find({ref.lower()!r})")

    def i(self, ref: str, pin: str | None = None) -> np.ndarray:
        """Current of a device, e.g. 'V1', 'R1', or a subcircuit pin: ('Q2', 'd').
        Sign is ngspice's: positive into the terminal (for V sources: into the + terminal)."""
        return self._dev(ref, "i({}:%s)" % pin.lower() if pin else "i({})")

    def p(self, ref: str) -> np.ndarray:
        """Power dissipated in a device listed in KiSim(power=[...]), in W."""
        return self._dev(ref, "{}:power")

    def find(self, pattern: str) -> list[str]:
        """Signal names containing pattern (case-insensitive)."""
        return [n for n in self.names if pattern.lower() in n]

    def at(self, name: str, time: float) -> float:
        """Signal value at a time (linear interpolation)."""
        return float(np.interp(time, self.t, self[name]))

    def plot(self, rows, title: str | None = None, file=None, xlim=None, show: bool = False):
        """Stacked plot, one axis per entry. rows: list of entries; a sub-list puts several
        entries on one axis. An entry is any of:
          - a KiCad net name: "+12V", "/EN", "Net-(Q2-D)"
          - a raw trace name: "i(V1)", "xq1:power", "v(x1.n12)" (case-insensitive); device
            quantities also by schematic ref: "Q1:power" -> "xq1:power", "D2:power" -> "xd2:power"
          - a (label, signal) tuple; signal is a name as above or an array, e.g.
            ("IL", (r.v("+12V") - r.v("Net-(R5-Pad2)")) / 68e-3)
          - an array (numpy or array-like), plotted as-is against r.t: r.i("V1"), r.p("Q2")
        e.g. r.plot(["+12V", ["/FB", "/FB_FILT"], "i(V1)", r.p("Q1")]).
        Time in ms. Returns (fig, axes)."""
        import matplotlib.pyplot as plt
        if not isinstance(rows, list):
            rows = [rows]
        rows = [[x] if isinstance(x, str) or not isinstance(x, list) else list(x) for x in rows]
        fig, axes = plt.subplots(len(rows), 1, sharex=True, figsize=(9, 1.8 * len(rows) + 0.6), squeeze=False)
        axes = axes[:, 0]
        for ax, row in zip(axes, rows):
            labeled = False
            ys = []
            for spec in row:
                label, y = self._curve(spec)
                ax.plot(self.t * 1e3, y, label=label)
                labeled = labeled or label is not None
                ys.append(np.asarray(np.real(y), dtype=float))
            # plain y tick labels, and flat traces get a minimum y-span of 1 % of the level
            # (at least 1e-3)
            ax.ticklabel_format(axis="y", useOffset=False)
            ally = np.concatenate(ys) if ys else np.array([0.0])
            lo, hi = float(np.nanmin(ally)), float(np.nanmax(ally))
            floor = max(1e-3, 1e-2 * max(abs(lo), abs(hi)))
            if hi - lo < floor:
                c = 0.5 * (lo + hi)
                ax.set_ylim(c - floor, c + floor)
            ax.grid(alpha=0.3)
            if labeled:
                ax.legend(fontsize=8, loc="upper left")
        axes[-1].set_xlabel("time (ms)")
        if xlim:
            axes[-1].set_xlim(*xlim)
        if title:
            axes[0].set_title(title)
        fig.tight_layout()
        if file:
            fig.savefig(file, dpi=110)
        if show:
            plt.show()
        return fig, axes

    def _curve(self, spec) -> tuple[str | None, np.ndarray]:
        """(label, y) for one plot entry: net/trace name, (label, signal) tuple, or array.
        A string is looked up as a raw trace name first ("i(V1)", "xq1:power"), then as a
        KiCad net name."""
        label, sig = spec if isinstance(spec, tuple) else (spec, spec)
        if isinstance(sig, str):
            key = sig.lower()
            if key not in self.names and ":" in key and "x" + key in self.names:
                key = "x" + key                      # schematic ref: "D2:power" -> "xd2:power"
            y = self[key] if key in self.names else self.v(sig)
        else:
            y = np.asarray(sig)
        return (label if isinstance(label, str) else None), y

    def resolve(self, name: str) -> str:
        """Raw trace name for a KiCad net name, raw name ("i(V1)"), schematic ref quantity
        ("Q1:power") or a unique substring ("comp_out"). KeyError lists near matches."""
        key = name.strip().lower()
        for cand in (key, f"v({self.node(key)})", "x" + key):
            if cand in self.names:
                return cand
        hits = self.find(re.escape(key))
        if len(hits) == 1:
            return hits[0]
        raise KeyError(f"{name!r}: " + (f"{len(hits)} matches, e.g. {hits[:8]}" if hits else "no such signal"))

    def snapshot(self, time: float | None = None, pattern: str | None = None) -> dict:
        """{trace name: value} at a time (default: the last point), optionally only names
        matching the regex pattern. The 'dump everything where it failed' view."""
        i = -1 if time is None else min(int(np.searchsorted(self.t, time)), len(self.t) - 1)
        names = self.find(pattern) if pattern else [n for n in self.names if n != "time"]
        return {n: float(self[n][i]) for n in names}

    def changing(self, points: int = 200, n: int = 10, t0: float | None = None, t1: float | None = None) -> list:
        """The n signals that move most in a window: [(name, peak-to-peak, last value)], sorted.
        Window: the last `points` samples (default), or t0..t1 seconds. On a failed run this
        points at what was oscillating / running away just before the solver gave up."""
        w = self.window(t0, t1) if t0 is not None and t1 is not None else slice(max(0, len(self.t) - points), None)
        rows = []
        for name in self.names:
            if name == "time":
                continue
            y = self[name][w]
            if len(y):
                rows.append((name, float(np.ptp(y)), float(y[-1])))
        return sorted(rows, key=lambda x: -x[1])[:n]

    def soa(self, curves: dict, d: str | None = None, s: str | None = None, dev: str | None = None,
            vds=None, i_d=None, t0: float | None = None, t1: float | None = None, file=None,
            title: str | None = None, show: bool = False, i_min: float = 1e-3):
        """Plot a transistor's V_DS / I_D trajectory onto its SOA curves (log-log), coloured by time.
        curves: {label: [(V, I), ...]} from the datasheet.
        V_DS: vds array, or nets d (drain) and s (source). I_D: i_d array, or dev = schematic ref
        whose power was saved (power=[...]): I_D = P / V_DS. Magnitudes are plotted, so P-channel
        parts work as they are. Only points with |I_D| > i_min are drawn. t0/t1: time window (s).
        Marks the start, the end and the point of peak power. Returns (fig, ax)."""
        import matplotlib.pyplot as plt
        v = np.abs(np.asarray(vds if vds is not None else self.v(d, s), dtype=float))
        if i_d is not None:
            i = np.abs(np.asarray(i_d, dtype=float))
        elif dev is not None:
            p = np.abs(self.p(dev))
            i = np.where(v > 1e-3, p / np.maximum(v, 1e-3), 0.0)
        else:
            raise ValueError("give i_d=... or dev=<ref with saved power>")
        w = self.window(t0, t1) if t0 is not None and t1 is not None else slice(None)
        t, v, i = self.t[w], v[w], i[w]
        on = (i > i_min) & (v > 1e-3)
        fig, ax = plt.subplots(figsize=(7.5, 6))
        styles = ["-", "--", "-.", ":"]
        used = {}
        for k, (label, pts) in enumerate(curves.items()):
            xs, ys = zip(*pts)
            ax.plot(xs, ys, styles[k % len(styles)], color="0.25", lw=1.2)
            # label at the curve's midpoint (geometric), staggered if two labels would overlap
            j = len(xs) // 2 if len(xs) > 2 else -1
            xm, ym = (np.sqrt(xs[0] * xs[-1]), np.sqrt(ys[0] * ys[-1])) if len(xs) == 2 else (xs[j], ys[j])
            key = (round(np.log10(xm), 1), round(np.log10(ym), 1))
            dy = 9 * used.get(key, 0)
            used[key] = used.get(key, 0) + 1
            ax.annotate(label, (xm, ym), fontsize=7, xytext=(4, 2 - dy), textcoords="offset points", color="0.2")
        if on.any():
            tt = (t[on] - t[on][0]) * 1e6
            sc = ax.scatter(v[on], i[on], c=tt, s=6, cmap="viridis", zorder=3)
            fig.colorbar(sc, ax=ax, label="time since conduction start (us)")
            k = int(np.argmax(v[on] * i[on]))
            ax.plot(v[on][0], i[on][0], "o", mfc="none", mec="g", ms=9, label="start")
            ax.plot(v[on][-1], i[on][-1], "s", mfc="none", mec="k", ms=9, label="end")
            ax.plot(v[on][k], i[on][k], "*", color="r", ms=12,
                    label=f"peak {v[on][k] * i[on][k]:.3g} W at {tt[k]:.3g} us")
            dur = (t[on][-1] - t[on][0]) * 1e6
            ax.set_title((title + ": " if title else "") + f"SOA, conducting {dur:.4g} us")
            ax.legend(fontsize=8, loc="lower left")
        else:
            ax.set_title((title + ": " if title else "") + "SOA (device never conducted)")
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlabel("|V_DS| (V)"), ax.set_ylabel("|I_D| (A)")
        ax.grid(True, which="both", alpha=0.25)
        fig.tight_layout()
        if file:
            fig.savefig(file, dpi=110)
        if show:
            plt.show()
        return fig, ax

    def debug(self):
        """Interactive probe prompt on this result, see debug()."""
        debug(self)

    def window(self, t0: float, t1: float) -> slice:
        """Index slice for t0 <= t <= t1, e.g. r.t[w], r.v('+24V')[w]."""
        i0, i1 = np.searchsorted(self.t, [t0, t1])
        return slice(i0, i1 + 1)


# --------------------------------------------------------------------------------------
# Test cases: stimulus + analyses + limits, run in parallel, summarised in one table.
# --------------------------------------------------------------------------------------
from dataclasses import dataclass, field


@dataclass
class Case:
    """One simulation case.

    name      tag of the run (results/<name>.cir/.raw/.png) and row label in the table
    sources / params / subs / tran   as for KiSim.run(), applied to this case only
    analyses  functions f(r: Result) -> dict. Scalar values are metrics (table columns);
              array values (same length as r.t) are extra curves added to the case plot.
    limits    {metric: (op, value)} with op one of "<", "<=", ">", ">=", "==", or a function
              f(value) -> bool. Checked metrics are marked ok / FAIL in the table.
    plot      rows for Result.plot(); None = no plot. Array curves from analyses are added.
    xlim      plot x-range in ms
    """
    name: str
    sources: dict | None = None
    params: dict | None = None
    subs: dict | None = None
    tran: str | None = None
    analyses: list = field(default_factory=list)
    limits: dict = field(default_factory=dict)
    plot: list | None = None
    xlim: tuple | None = None


_OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b,
        ">=": lambda a, b: a >= b, "==": lambda a, b: a == b}


def _check(value, limit) -> bool:
    if callable(limit):
        return bool(limit(value))
    op, ref = limit
    return bool(_OPS[op](value, ref))


def _fail_report(name: str, partial: "Result", err: str, file=None, points: int = 200, rows: int = 6) -> None:
    """Print what moved most just before a failed run stopped and save a zoomed plot of it
    (time axis: microseconds before the last point)."""
    import matplotlib.pyplot as plt
    top = partial.changing(points=points, n=rows)
    t_end = float(partial.t[-1])
    w = slice(max(0, len(partial.t) - points), None)
    span = t_end - float(partial.t[w][0])
    print(f"\n[{name}] stopped at t = {t_end:.6g} s  ({err})")
    print(f"  {len(partial.names) - 1} signals saved; moving most in the last {span * 1e6:.3g} us:")
    for n_, ptp, last in top:
        print(f"    {n_:34s} swing {ptp:11.4g}   last {last:11.5g}")
    if file is None or not top:
        return
    fig, axes = plt.subplots(len(top), 1, sharex=True, figsize=(9, 1.6 * len(top) + 0.8), squeeze=False)
    x = (partial.t[w] - t_end) * 1e6
    for ax, (n_, _, _) in zip(axes[:, 0], top):
        ax.plot(x, partial[n_][w], marker=".", ms=3, lw=0.8, label=n_)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.grid(alpha=0.3), ax.legend(fontsize=8, loc="upper left")
    axes[0, 0].set_title(f"{name}: last {points} points before failure at {t_end:.6g} s")
    axes[-1, 0].set_xlabel("time before failure (us)")
    fig.tight_layout(), fig.savefig(file, dpi=110), plt.close(fig)
    print(f"  plot: {file}")


def run_cases(sim: "KiSim", cases: list, parallel: bool = True, workers: int | None = None,
              cache: bool = True, show: bool = False, debug: bool = False) -> dict:
    """Run cases (in parallel by default: each case is its own ngspice process), apply each
    case's analyses, check limits, save a plot per case to sim.workdir/<name>.png and print a
    summary table. A case whose simulation fails is reported, the others still run; for each
    failed case the waveforms up to the failure are kept ("partial"), the fastest-moving signals
    are printed and plotted to <name>_fail.png.
    debug=True: re-run each failed case with every node saved (save=[...] ignored, subcircuit
    internals included) before reporting, then open the interactive probe prompt (debug()) on
    the first failure.
    Returns {name: {"result": Result | None, "metrics": dict, "ok": bool | None, "error": str,
    "partial": Result | None}}."""
    from concurrent.futures import ThreadPoolExecutor
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def simulate(c):
        try:
            return c, sim.run(params=c.params, tag=c.name, cache=cache, subs=c.subs,
                              sources=c.sources, tran=c.tran), "", None
        except Exception as e:                       # report, keep going with the other cases
            msg = str(e)
            m = re.search(r"Timestep too small[^\n]*|Error[^\n]*", msg)
            partial = getattr(e, "partial", None)
            if debug:                                # same case again, every node kept
                try:
                    sim.run(params=c.params, tag=c.name + "__dbg", cache=False, subs=c.subs,
                            sources=c.sources, tran=c.tran, save_all=True)
                except Exception as e2:
                    partial = getattr(e2, "partial", None) or partial
            return c, None, (m.group(0) if m else msg.strip().splitlines()[-1] if msg.strip() else "failed"), partial

    if parallel and len(cases) > 1:
        with ThreadPoolExecutor(max_workers=workers or len(cases)) as ex:
            done = list(ex.map(simulate, cases))
    else:
        done = [simulate(c) for c in cases]

    out = {}
    for c, r, err, partial in done:
        metrics, curves, ok = {}, [], None
        if r is not None:
            for f in c.analyses:
                try:
                    res = f(r) or {}
                except Exception as e:
                    res = {f"{f.__name__} ERROR": f"{type(e).__name__}: {e}"}
                for k, v in res.items():
                    if np.ndim(v) == 1 and len(v) == len(r.t):
                        curves.append((k, np.asarray(v)))
                    else:
                        metrics[k] = v
            checks = [_check(metrics[k], lim) for k, lim in c.limits.items() if k in metrics]
            ok = all(checks) if checks else None
            if c.plot is not None or curves:
                fig, _ = r.plot(list(c.plot or []) + curves, title=c.name, xlim=c.xlim,
                                file=sim.workdir / f"{c.name}.png")
                if not show:
                    plt.close(fig)
        out[c.name] = {"result": r, "metrics": metrics, "ok": ok, "error": err, "partial": partial}

    # summary table
    cols = list(dict.fromkeys(k for v in out.values() for k in v["metrics"]))
    def fmt(name, k):
        v = out[name]["metrics"].get(k)
        if v is None:
            return "-"
        s = f"{v:.4g}" if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else str(v)
        lim = next((c.limits.get(k) for c in cases if c.name == name), None)
        return s + ((" ok" if _check(v, lim) else " FAIL") if lim is not None else "")
    w0 = max(len(n) for n in out) + 2
    widths = [max(len(k), *(len(fmt(n, k)) for n in out)) + 2 for k in cols]
    print("case".ljust(w0) + "".join(k.rjust(w) for k, w in zip(cols, widths)) + "  result")
    for n, v in out.items():
        res = "FAILED: " + v["error"] if v["error"] else {True: "pass", False: "FAIL", None: ""}[v["ok"]]
        print(n.ljust(w0) + "".join(fmt(n, k).rjust(w) for k, w in zip(cols, widths)) + "  " + res)
    failed = [(n, v) for n, v in out.items() if v["partial"] is not None]
    for n, v in failed:
        _fail_report(n, v["partial"], v["error"], file=sim.workdir / f"{n}_fail.png")
    if show:
        plt.show()
    if debug and failed:
        globals()["debug"](failed[0][1]["partial"], title=failed[0][0])
    return out


# --------------------------------------------------------------------------------------
# Stimulus building: piecewise waveforms and reusable scenario pieces.
# --------------------------------------------------------------------------------------
class Wave:
    """Piecewise-linear waveform built step by step; str(w) / w.pwl gives the PWL string.

        Wave(8).ramp(12, 1e-3).hold(1.5e-3).ramp(20, 0.5e-3).hold(1.5e-3).ramp(12, 0.5e-3)
        Wave(12).hold(3e-3).step(0, 1e-6).hold(2e-3).step(12, 1e-6)      # power cycle

    hold(d): stay for d seconds. ramp(v, d): go linearly to v over d seconds.
    step(v, rise=1e-6): fast edge to v. at(t): jump the clock to absolute time t (holding).
    After the last point the value is held forever (PWL semantics)."""

    def __init__(self, v0: float):
        self.pts = [(0.0, float(v0))]

    @property
    def t(self) -> float:
        return self.pts[-1][0]

    @property
    def v(self) -> float:
        return self.pts[-1][1]

    def hold(self, d: float) -> "Wave":
        self.pts.append((self.t + d, self.v))
        return self

    def ramp(self, v: float, d: float) -> "Wave":
        self.pts.append((self.t + d, float(v)))
        return self

    def step(self, v: float, rise: float = 1e-6) -> "Wave":
        return self.ramp(v, rise)

    def at(self, t: float) -> "Wave":
        if t > self.t:
            self.hold(t - self.t)
        return self

    @property
    def pwl(self) -> str:
        return pwl(*self.pts)

    def __str__(self) -> str:
        return self.pwl


def stim(*parts: dict, **kw) -> dict:
    """Merge scenario pieces into Case keyword arguments. Each piece is a dict with any of
    sources / params / subs / tran; later pieces override earlier ones per key.
        Case("ov_fast", **stim(supply_ramp(rate=16e3), load_step(9)), analyses=[...])"""
    out: dict = {}
    for p in (*parts, kw):
        for k, v in p.items():
            if k in ("sources", "params", "subs") and isinstance(v, dict):
                merged = dict(out.get(k) or {})
                for kk, vv in v.items():          # params: merge per instance
                    if k == "params" and isinstance(vv, dict) and isinstance(merged.get(kk), dict):
                        merged[kk] = {**merged[kk], **vv}
                    else:
                        merged[kk] = vv
                out[k] = merged
            else:
                out[k] = v
    return out


def set_pulse(net: str, level: float, t0: float, width: float, ron: float = 1e-3,
              tag: str = "set") -> dict:
    """Single-event transient per ECSS-Q-ST-60-15 5.3y: force `net` (KiCad net name) to `level`
    volts for `width` seconds from `t0`, through a switch of resistance `ron`.
    The switch works AGAINST the IC model's own output, so ron must be far below the IC's output
    impedance for the ECSS "voltage directly at the IC output" (default 1 mOhm; 1 Ohm against a
    0.1 Ohm regulator output only moved a 5 V rail to 5.6 V in a test). Realistic variant: size
    ron from the part's output current limit, ron ~ (level - Vnominal) / Ilim. A long width with
    level=0 models a regulator protection dropout (Johnston 2006). Returns a stim() piece; give
    each SET in one case its own tag.
        Case("set_en", **stim(set_pulse("/EN", 0, 3e-3, 10e-6)), analyses=[...])"""
    node, t = Result.node(net), tag.lower()
    lines = (f"* SET {t}: {net} -> {level} V for {width:g} s at {t0:g} s, ron={ron:g}\n"
             f"V{t}_f {t}_f 0 DC {level}\n"
             f"S{t} {node} {t}_f {t}_c 0 {t}_sw\n"
             f"V{t}_c {t}_c 0 PULSE(0 1 {t0:g} 1n 1n {width:g} 1)\n"
             f".model {t}_sw SW(vt=0.5 vh=0.1 ron={ron:g} roff=1e12)\n")
    # zero-width match in front of .end; the (?#tag) comment keeps keys unique per SET
    return {"subs": {rf"^(?=\.end\s*$)(?#{t})": lines}}


def set_short(net_a: str, net_b: str, t0: float, width: float, ron: float = 0.3,
              tag: str = "sets") -> dict:
    """Regulator SET as measured (Irom 2008, HS-117RH): an ion saturates the pass transistor, so
    short `net_a` (regulator input) to `net_b` (output) through `ron` for `width` seconds from
    `t0`. Irom's worst case from laser data: ~1 us at 0.3 Ohm. The source is the real
    upstream rail, so the peak comes out of the input/output capacitor charge sharing
    (Johnston 2006 Fig. 11). Returns a stim() piece.
        Case("short_rails", **stim(set_short("+12V", "+5V", 3e-3, 1e-6)), analyses=[...])"""
    a, b, t = Result.node(net_a), Result.node(net_b), tag.lower()
    lines = (f"* SET {t}: {net_a} <-> {net_b} for {width:g} s at {t0:g} s, ron={ron:g}\n"
             f"S{t} {a} {b} {t}_c 0 {t}_sw\n"
             f"V{t}_c {t}_c 0 PULSE(0 1 {t0:g} 1n 1n {width:g} 1)\n"
             f".model {t}_sw SW(vt=0.5 vh=0.1 ron={ron:g} roff=1e12)\n")
    return {"subs": {rf"^(?=\.end\s*$)(?#{t})": lines}}


# --------------------------------------------------------------------------------------
# Corners: expand one case into tolerance / parameter variants (worst-case analysis).
# --------------------------------------------------------------------------------------
_SI = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3, "k": 1e3, "g": 1e9, "t": 1e12}


def spice_num(s) -> float:
    """'4.7k' -> 4700.0, '4.7n' -> 4.7e-9, '1meg' -> 1e6, numbers pass through."""
    if isinstance(s, (int, float)):
        return float(s)
    m = re.match(r"^\s*([-+]?[\d.]+(?:e[-+]?\d+)?)\s*(meg|[fpnumkgt])?", s.lower())
    if not m:
        raise ValueError(f"not a SPICE number: {s!r}")
    return float(m.group(1)) * (1e6 if m.group(2) == "meg" else _SI.get(m.group(2) or "", 1.0))


def tol(nominal, rel: float) -> list[str]:
    """[min, nom, max] for a value with relative tolerance: tol("10k", 0.01)."""
    n = spice_num(nominal)
    return [f"{n * (1 - rel):.6g}", f"{n:.6g}", f"{n * (1 + rel):.6g}"]


def corners(case: "Case", vary: dict, mode: str = "extremes") -> list:
    """Expand a Case into variants. vary maps what to change to a list of values:
        "R1": ["9.9k", "10k", "10.1k"]              two-terminal part value (via sources)
        "X1.VREF": ["1.2", "1.3"]                     instance parameter (via params)
        "V1": [Wave(...), Wave(...)]                   source waveform
    mode: "extremes"  every combination of each list's first and last value (2^n runs)
          "factorial" every combination of all listed values
          "oat"       one at a time: each value of each parameter, the others at their
                      middle (nominal) value
    Variant names: <case>__R1=10.1k__X1.VREF=1.3 (unique tags, safe as file names)."""
    import itertools
    keys = list(vary)
    vals = {k: list(v) for k, v in vary.items()}
    nom = {k: v[(len(v) - 1) // 2] for k, v in vals.items()}    # middle; first of an even list
    if mode == "extremes":
        combos = list(itertools.product(*[[v[0], v[-1]] if len(v) > 1 else v for v in vals.values()]))
    elif mode == "factorial":
        combos = list(itertools.product(*vals.values()))
    elif mode == "oat":
        combos, seen = [], set()
        for k in keys:
            for v in vals[k]:
                c = tuple(v if kk == k else nom[kk] for kk in keys)
                if c not in seen:
                    seen.add(c), combos.append(c)
    else:
        raise ValueError(f"mode {mode!r}")

    def label(v):
        s = v.pwl if isinstance(v, Wave) else str(v)
        return s if len(s) <= 12 else f"w{abs(hash(s)) % 10**6:06d}"

    out = []
    for combo in combos:
        sources = dict(case.sources or {})
        params = {k: dict(v) for k, v in (case.params or {}).items()}
        tag = [case.name]
        for k, v in zip(keys, combo):
            if "." in k:                                   # instance parameter
                inst, par = k.split(".", 1)
                params.setdefault(inst, {})[par] = str(v)
            else:
                sources[k] = str(v)
            tag.append(f"{k}={label(v)}")
        name = re.sub(r"[^\w.=+-]", "_", "__".join(tag))
        out.append(Case(name=name, sources=sources or None, params=params or None, subs=case.subs,
                        tran=case.tran, analyses=case.analyses, limits=case.limits,
                        plot=case.plot, xlim=case.xlim))
    return out


def worst(results: dict, metric: str, how: str = "max", prefix: str | None = None):
    """Worst corner for a metric from run_cases() output: (case name, value).
    how: "max" or "min". prefix: only cases whose name starts with it (one corner family)."""
    vals = [(n, v["metrics"][metric]) for n, v in results.items()
            if metric in v["metrics"] and (prefix is None or n.startswith(prefix))
            and isinstance(v["metrics"][metric], (int, float, np.floating))]
    if not vals:
        return None
    return (max if how == "max" else min)(vals, key=lambda x: x[1])


# --------------------------------------------------------------------------------------
# Interactive probe prompt: look at any signal of a (failed or finished) run.
# --------------------------------------------------------------------------------------
_DEBUG_HELP = """Python prompt (ptpython: history, arrow keys, tab completion). Times in ms.
A signal is a KiCad net, a raw name or a unique part of one; several in one string also work.
  ls("regex")                  list signals (all, or matching)
  p("+5V", "GND")         plot on one axis        p("+5V GND | /EN")   '|' = new axis
  d("+5V", "GND")         plot the difference a - b
  z(t0, t1)                    zoom to t0..t1 ms;   z()  = whole run
  zf(us=50)                    zoom to the last microseconds before the end / failure
  top(n=10)                    signals moving most in the current zoom window
  last("regex")                values at the last point (or at the zoom end)
  at(t, "regex")               values at time t (ms)
  sig["v(xu1...                dict of all signal names, tab-completes inside the brackets
  r, np, plt                   the Result, numpy, pyplot: r.v("+5V", "GND"), r["v(xu1.p11)"], r.t
  hlp()                        this text            exit: Ctrl-D"""


def debug(target, title: str | None = None) -> None:
    """Interactive probe prompt on a Result, a SimError (its partial result) or a .raw file path:
        debug(e.partial)      debug("results/case1.fail.raw")      python kisim.py results/x.fail.raw
    A ptpython prompt with the helper functions of _DEBUG_HELP in scope;
    without ptpython or a terminal it falls back to a plain 'cmd args' line prompt.
    Plots open in a window when a display is available, otherwise they go to debug_N.png."""
    import sys
    import matplotlib
    import matplotlib.pyplot as plt
    r = target.partial if isinstance(target, SimError) else target if isinstance(target, Result) else Result(Path(target))
    if r is None or r.t is None:
        print("nothing to debug (no transient data)")
        return
    gui = matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template")
    if gui:
        plt.ion()
    state = {"zoom": None, "n": 0}

    def win():
        zm = state["zoom"]
        return r.window(zm[0] * 1e-3, zm[1] * 1e-3) if zm else slice(None)

    def show(rows):
        fig, _ = r.plot(rows, title=title, xlim=state["zoom"])
        if gui:
            fig.show(), fig.canvas.draw_idle()
            try:
                fig.canvas.flush_events()
            except Exception:
                pass
        else:
            state["n"] += 1
            fig.savefig(f"debug_{state['n']}.png", dpi=110), plt.close(fig)
            print(f"  saved debug_{state['n']}.png")

    def ls(pattern: str = ""):
        """List signals (all, or matching the regex)."""
        names = r.find(pattern) if pattern else [n for n in r.names if n != "time"]
        print("  " + "\n  ".join(names) if names else "  (none)")

    def p(*signals):
        """Plot signals. p("a", "b") one axis; p("a b | c") '|' starts a new axis."""
        groups = " ".join(signals).split("|")
        rows = [[(n, r[r.resolve(n)]) for n in g.split()] for g in groups if g.strip()]
        show(rows) if rows else print('  p("signal", ...)')

    def d(a: str, b: str):
        """Plot the difference a - b."""
        show([[(f"{a} - {b}", r[r.resolve(a)] - r[r.resolve(b)])]])

    def z(t0: float | None = None, t1: float | None = None):
        """Zoom to t0..t1 ms; z() = whole run."""
        state["zoom"] = (float(t0), float(t1)) if t0 is not None and t1 is not None else None
        print(f"  zoom: {state['zoom'] or 'whole run'}")

    def zf(us: float = 50.0):
        """Zoom to the last `us` microseconds before the end / failure."""
        state["zoom"] = (r.t[-1] * 1e3 - float(us) * 1e-3, r.t[-1] * 1e3)
        print(f"  zoom: last {float(us):g} us  ({state['zoom'][0]:.6f} .. {state['zoom'][1]:.6f} ms)")

    def top(n: int = 10):
        """Signals moving most in the current zoom window."""
        w = win()
        for n_, ptp, last_ in r.changing(n=int(n), t0=r.t[w][0], t1=r.t[w][-1]):
            print(f"  {n_:34s} swing {ptp:11.4g}   last {last_:11.5g}")

    def last(pattern: str = ""):
        """Values at the last point (or at the zoom end), optionally only names matching the regex."""
        t = state["zoom"][1] * 1e-3 if state["zoom"] else None
        for n_, val in r.snapshot(t, pattern or None).items():
            print(f"  {n_:34s} {val:12.6g}")

    def at(t_ms: float, pattern: str = ""):
        """Values at time t (ms)."""
        for n_, val in r.snapshot(float(t_ms) * 1e-3, pattern or None).items():
            print(f"  {n_:34s} {val:12.6g}")

    def hlp():
        print(_DEBUG_HELP)

    funcs = {"ls": ls, "p": p, "d": d, "z": z, "zf": zf, "top": top, "last": last, "at": at, "hlp": hlp}
    print(f"{title or 'run'}: {len(r.t)} points, t = 0 .. {r.t[-1] * 1e3:.6g} ms, {len(r.names) - 1} signals.  hlp() = help")

    try:
        from ptpython.repl import embed
        have_pt = sys.stdin.isatty() and sys.stdout.isatty()
    except ImportError:
        have_pt = False

    if have_pt:
        ns = {**funcs, "r": r, "np": np, "plt": plt, "sig": {n: n for n in r.names if n != "time"}}

        def pump():                                   # let matplotlib windows handle events
            from matplotlib._pylab_helpers import Gcf
            for mgr in Gcf.get_all_fig_managers():
                try:
                    mgr.canvas.flush_events()
                except Exception:
                    pass

        def configure(repl):
            # ptpython reads input in a second thread and blocks this (GUI) thread in join():
            # plot windows would freeze. Run the prompt thread ourselves and pump GUI events here.
            import gc
            import threading
            import time
            app_run = repl.app.run

            def run(pre_run=None, in_thread=False, **kw):
                box = {}

                def target():
                    try:
                        box["result"] = app_run(pre_run=pre_run, in_thread=False, handle_sigint=False, **kw)
                    except BaseException as e:
                        box["error"] = e

                th = threading.Thread(target=target, daemon=True)
                th.start()
                n = 0
                while th.is_alive():
                    pump() if gui else None
                    n += 1
                    if n % 25 == 0:                   # garbage of closed windows: collect it HERE
                        gc.collect()
                    time.sleep(0.02)
                if "error" in box:
                    raise box["error"]
                return box["result"]

            repl.app.run = run
            repl.show_docstring = True
            repl.insert_blank_line_after_output = False
            repl.enable_dictionary_completion = True      # sig["v(xu1... completes signal names
            repl.confirm_exit = False
            repl.terminal_title = f"kisim debug: {title or 'run'}"

        hist = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kisim_debug_history"
        hist.parent.mkdir(parents=True, exist_ok=True)
        # Tk objects of a closed plot window must be freed in this (GUI) thread. Python's cyclic
        # garbage collector runs in whichever thread allocates, i.e. also in the prompt thread
        # ("RuntimeError: main thread is not in main loop"). So: automatic collection off while
        # the prompt is open, collected by hand from the GUI thread in run() above.
        import gc
        gc_was_on = gc.isenabled()
        gc.disable()
        try:
            embed(globals=ns, locals=ns, configure=configure, history_filename=str(hist))
        except (EOFError, SystemExit):
            pass
        finally:
            gc.collect()
            if gc_was_on:
                gc.enable()
    else:                                            # fallback: plain 'cmd args' line prompt
        while True:
            try:
                line = input("kisim> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            cmd, _, arg = line.partition(" ")
            arg = arg.strip()
            try:
                if cmd in ("q", "quit", "exit"):
                    break
                elif cmd in ("h", "help", "?", "hlp"):
                    hlp()
                elif cmd in ("z", "zf", "top"):
                    funcs[cmd](*[float(x) for x in arg.split()])
                elif cmd == "at":
                    t_ms, _, pat = arg.partition(" ")
                    at(float(t_ms), pat.strip())
                elif cmd == "d":
                    d(*arg.split())
                elif cmd in ("ls", "p", "last"):
                    funcs[cmd](arg) if arg else funcs[cmd]()
                else:
                    print("  unknown command; h = help")
            except Exception as e:
                print(f"  {type(e).__name__}: {e}")
    if gui:
        plt.ioff()


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("usage: python kisim.py <file.raw>      interactive probe prompt on a raw file\n\n" + _DEBUG_HELP)
    else:
        debug(sys.argv[1], title=Path(sys.argv[1]).name)
