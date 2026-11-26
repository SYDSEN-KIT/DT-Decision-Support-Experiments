# components/ — bundled copy of PySPN

This folder is a copy of the `components/` package of PySPN
(https://github.com/jo-chr/pyspn), the stochastic Petri net library we use as
the simulation engine. We took it from the upstream repository at commit
`77d818d` (16 September 2025) and changed it for this case study. It is
included here so the repository runs without installing PySPN separately and
so the results do not change when PySPN changes.

PySPN is licensed under the GNU General Public License v3.0, and so is this
repository (see `../LICENSE`).

## What we changed

- `spn.py`: `add_place`, `add_transition` and the `add_*_arc` methods on the
  `SPN` class, so a net can be built with method calls. Optional "parallel
  timing" for transitions (one clock per token instead of one per transition).
  The case-study model does not use it.
- `spn_simulate.py`: the simulation loop needed for parallel timing
  (`sample_firing_delay`, `start_parallel_instances`, `fire_parallel_instance`,
  `find_next_firing`). Without parallel timing, transitions behave as in
  upstream PySPN.
- `spn_visualization.py`: `draw_spn` takes a `rankdir` argument and shows how
  many tokens are in service. With `render=False` it only builds the graph
  without writing a file; the app uses this to draw the net in the browser.
- `spn_io.py`: new function `export_spn_pnml`, which writes a net to a PNML
  file. The app uses it for the PNML files in the decision package.

`RNGFactory.py` is unchanged.

## Random numbers

PySPN draws delays with `scipy.stats.<distribution>.rvs` and picks between
competing immediate transitions with `random.uniform`. Both use the global
NumPy and Python random generators. `spn_model.run_simulation` seeds both
before every replication, which is why a run can be repeated exactly.
