## ion_CSP 2.3.12

This release consolidates the recent production hardening of the CSP workflow.

### Highlights

- Added fail-closed Apptainer execution for remote Slurm MLP workers. Runtime receipts are bound to the Python interpreter, model, container image and external overlay digests.
- Preserved executable container helper scripts through production staging and sanitized inherited Apptainer/Singularity environment controls.
- Recorded LBFGS step exhaustion as per-structure nonconvergence, retained structured failure records and resumed only complete `CONTCAR`/`OUTCAR` pairs.
- Added guarded Slurm submission recovery for ambiguous scheduler responses without duplicate submission.
- Replaced energy-derived candidate directory names with stable `candidate_<index>` tokens while retaining ranking metadata.
- Added hash- and timestamp-addressed VESTA snapshots for exported Final POSCAR structures.
- Updated complete/minimal configuration examples, delivery schema, CLI forwarding and usage documentation.

### Validation

- 878 repository tests passed in the project environment.
- The wheel and source archive attached to this draft are rebuilt directly from the verified `V2.3.12` tag.
- `SHA256SUMS.txt` contains the checksums of both attached distributions.

### Publication note

Publishing this draft triggers the repository's configured PyPI publication and Conda environment validation workflows.
