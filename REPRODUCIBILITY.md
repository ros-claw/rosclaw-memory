# Reproducibility

See [reproduction protocol](docs/REPRODUCIBILITY.md) and
[R3 operator instructions](repro/R3/R3_OPERATOR_README.md).
R0/R1 audit retained evidence; R2 is same-host GPU execution; R3 requires another
physical host and independent asset retrieval. The native Integrated Full16 run
has its own evidence scope and is not covered by a PatternLock certificate.

`make paper-release` rebuilds the local manuscript and deterministic evidence
and reproduction archives. It requires the retained local receipt trees and
private `paper/` package; a public clone alone is insufficient for that target.
`make closeout-check` checks the public portion of the final freeze; if private
paper bindings are absent, the verifier explicitly reports a public-only check.

Build dependencies: Python 3.10, NumPy, SciPy, Matplotlib, pytest, Poppler
(`pdfinfo`), and Tectonic. Set `TECTONIC` to its executable path; this machine
uses the locally retained Tectonic 0.17.0 musl binary. `SOURCE_DATE_EPOCH` is
fixed by the release builder for deterministic PDFs. First-time Tectonic builds
may download TeX packages. This paper build is not the network-isolated GPU run.

Local tests exclude one historical prelaunch-only assertion requiring Attempt 4
output directories to be absent. Deleting those preserved failed-attempt
directories merely to make that assertion pass would violate evidence retention.
Optional report-rendering tests may skip; the receipt records the actual counts.
Public CI checks runnable authority/receipt/reproduction contracts and the public
freeze subset. It does not claim to rerun unavailable private manuscript inputs.
