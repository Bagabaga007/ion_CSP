# Changelog

## Latest Changes

### V2.3.12 (2026-12-03)

- Add a fail-closed Apptainer MLP execution mode for remote Slurm workers. Bind runtime receipts to the interpreter, model, container image and external overlay digests, sanitize inherited container variables, and preserve executable helper scripts through production staging.
- Treat LBFGS step exhaustion as per-structure nonconvergence, persist structured failure records, resume only complete `CONTCAR`/`OUTCAR` pairs, and retain successful structures without reporting unconverged structures as successful.
- Add guarded Slurm submission recovery for ambiguous scheduler responses so an accepted Job ID is recovered without duplicate submission, while keeping dispatcher retry counts bounded.
- Replace energy-derived candidate directory names with stable `candidate_<index>` tokens, preserve ranking metadata in CSV output, and support the new and legacy identifiers in validation.
- Generate hash- and timestamp-addressed VESTA snapshots for exported final POSCAR files, including three crystallographic views and explicit snapshot status records.
- Align complete/minimal configuration examples, delivery schema, CLI forwarding and usage documentation with container MLP execution, final-stage snapshot generation and recovery behavior.
- Validation baseline: 878 tests passed in the project environment, including production staging, receipt provenance, nonconvergence, Slurm recovery, candidate naming and VESTA snapshot regressions.

### V2.3.7 (2026-10-30)

- Add opt-in, LocalContext + Shell-only VASP file-limit metadata capture: each MPI rank records its exact pre-exec soft/hard `RLIMIT_FSIZE`, and each VASP stage records bounded allowlisted output path/size metadata before dispatcher cleanup.
- Preserve the direct VASP command by default, restore native `SIGXFSZ`/`SIGPIPE` handling in the opted-in launcher, and reject remote/scheduler diagnostic dispatch before task submission.
- Keep `candidate_at_limit` as a size-based candidate rather than proof of the offending write descriptor. No new scientific run is claimed for this source release.

### V2.3.6 (2026-10-23)

- Pin the Linux MLP runtime to DeepMD 3.2.0, Torch 2.11.0 and Triton 3.6.0; reject incompatible Python/ASE/runtime versions before bulk optimization.
- Add an opt-in, scheduler-allocation-gated POSCAR probe that exercises the actual model's forces, stress and bounded cell optimizer; bind successful receipts to the model hash and interpreter before DeepMD/DPA4 submission.
- Default to one MLP worker, preserve scheduler thread settings, capture serializable per-POSCAR tracebacks, stop on the first worker failure and disable dpdispatcher resubmission for unchanged MLP jobs.
- Recover only diagnostic logs after failed dispatch and cancel sibling scheduler Jobs using dpdispatcher's actual Job objects. Local unallocated-probe acceptance remains explicit and disabled for SSH cluster execution.
- Relax nine core scientific Python dependencies from exact pins to inclusive minimum versions in `pyproject.toml` and `environment.yml`; keep `uv.lock` as the reproducible resolution and the DeepMD/Torch/Triton MLP runtime as an exact ABI pairing.
- Accept official Torch 2.11 CUDA wheel local-version suffixes such as `2.11.0+cu126` in MLP preflight, receipt validation, local readiness and worker checks while preserving the exact public-version ABI gate.
- Record full runtime-probe tracebacks and failed/completed stage markers in MLP receipts, preserving original exception types and immutable C-extension exception chains; normalize unexpected CUDA metadata to JSON-safe values.
- Local regression suite: 731 tests passed with the existing core environment; the first GPU probe returned `StopIteration` and a bounded diagnostic retest remains to be evaluated.

### b741a15 (2026-09-25)

chore: record verified ion_CSP release manifest

### bd4b636 (2026-09-25)

feat: freeze three-end delivery and VASP workflow hardening

### 1955af5 (2026-09-04)

feat: support legacy geometry-only snapshots

### 2e25ab1 (2026-09-03)

feat: add bonded multi-view structure snapshots

### 57af191 (2026-09-03)

ci: update GitHub Actions dependencies

### 663385f (2026-09-03)

fix: remediate dependency security alerts

### 301fdd6 (2026-09-03)

release: bump version to 2.3.5

### fb0f3d7 (2026-09-03)

refactor: harden CSP topology and VASP workflows

### 0605f61 (2026-08-31)

Release v2.3.4

### 9003537 (2026-08-11)

feat(docker): 生产就绪优化（方案B完成）

### d0c0495 (2026-07-07)

Add HPC head-node guard for Shell+SSHContext, bump version to 2.3.3

### 1281efa (2026-07-02)

● All fixes are complete. Full suite: 456 passed, 100% coverage maintained.

## V2.3.0

### cc760c4 (2026-03-05)

Implemented complete 4-tier test pyramid (420 tests) Achieved 99.39% code coverage (up from 99.36%)

### b497b28 (2026-03-02)

Improve task_manager.py test coverage from 72% to 98.59%

### a17d6c1 (2026-03-02)

Refactor VaspProcessing module and enhance test coverage to 88%

### 53b44c8 (2026-02-28)

Enhance tests for molecule identification and improve coverage of codes

## V2.2.6

### f05f61c (2025-12-12)

Update version number to 2.2.6. Refactoring and testing various functional scripts, and increasing the statement coverage and branch coverage of some tests to 100%.

### 57fbdb5 (2025-10-28)

Refactor tests and add new test cases for MLP density reading and VASP processing

### 209b092 (2025-10-13)

Update test_identify_molecules.py

## V2.2.5

### 63c92f7 (2025-10-13)

Update version number to 2.2.5, refactoring the molecular output formatting function, unifying the element output order, and optimizing log recording;  Update VASP processing class to improve energy and density reading logic, and fix exception handling.

## V2.2.4

### 5a1bcaf (2025-10-11)

Update version number to 2.2.4, add the function of sorting by energy after MLP optimization and refactor ReadMlpDensity and VaspProcessing class for improved file handling and logging.

### 7442bf5 (2025-08-04)

Refactoring the SmilesProcessing class to support the Path type, updating initialization methods, fixing error handling for invalid SMILES, and adding unit tests to validate functionality of convert_SMILES module.

### 1b60821 (2025-07-22)

Fix the version dependency of deepmd kit in pyproject.toml and requirements. txt, refactor log_ and_time. py to support the Path type, add unit testing for mlp. opt. py, and improve the test cases for test_ log_ and time. py.

### 12e7aa8 (2025-07-10)

Update version number to 2.2.3, remove redundant egg info files, and add ignore for *. egg info.

## V2.2.3

### 42fad92 (2025-07-10)

Stabilized version functionality, restored import of cell filters, and resumed use of UnitCellFilter to optimize atomic structure pressure constraints.

## V2.2.2

### 19a1b2d (2025-07-04)

Adjust the sleep time in task_manager and add molecular recognition test cases.

### d914d90 (2025-07-03)

Update the version to 2.2.2. The redundant output content of the console is greatly reduced to control the size of the console. log file. Specifically, the redundant log records are reduced in gen_opt when exceptions occur in the structure generation process, and the redundant log records in gen_opt and read_mlp_density are reduced when calling the phonopy toolkit.

## V2.2.1

### 0a77f51 (2025-07-01)

Due to the unsatisfactory performance of Mattersim in testing, we switched back to fine-tuning the machine learning potential of DP.  The performance of ExpCellFilter in testing is easier to identify experimental structures compared to UnitCellFilter, so it is changed to call ExpCellFilter in mlp_opt.py.

### 1754cc7 (2025-06-30)

Update version number to 2.2.1, fix file copying logic in main_EE workflow, update mlp_opt.py to use MatterSimCalculator to develop calculation efficiency.

### d6abfb5 (2025-06-28)

Optimize the environment variable settings in mlp_opt.py to disable numpy's multithreading and ensure the stability of multi-threaded computation.

## V2.2.0

### 18b9eba (2025-06-28)

Optimize the file copying logic in vasp_processing to ensure that copying operations are only performed when the file exists; Update sorting parameters to support 'NC_ratio' and modify the relevant CSV file names accordingly.

### 14ffac2 (2025-06-27)

Update version number to 2.2.0, optimize file replication logic in VASP processing, add error handling to ensure errors are recorded when files do not exist, modify README and CHANGELOG to reflect the latest changes.

## V2.1.9

### 8ad4b47 (2025-06-27)

Modify the hooks of post-commit to use self-written python script.

### 30a2f56 (2025-06-27)

Optimize the file copying logic in VASP processing to ensure that copying operations are only performed when files exist

### 0acedac (2025-06-27)

Update the version number to 2.1.9, adjust the version detection error information in the task manager, optimize the error handling of multiple modules, optimize the EE workflow, make its operation and calling more stable, and work logic more rigorous.

## V2.1.8

### b534c0e (2025-06-23)

Update version number to 2.1.8, optimize error handling in code, and update multiple modules to improve readability and functionality.

### b68c9ac (2025-06-19)

Update dependencies, improve documentation, and enhance error handling

### 162ddc4 (2025-06-16)

Use git hooks to automatcally update CHANGELOG.md

### 80f0d24 (2025-06-16)

Merge branch 'main' of https://github.com/Bagabaga007/ion_CSP

### bf651e6 (2025-06-16)

Update GitHub Actions workflow to trigger builds upon release, modify the steps for updating CHANGELOG to ensure proper installation of dependencies, update version number to 2.1.6, and optimize the generation format of CHANGELOG.

### 5c3c950 (2025-06-16)

Update update_changelog.yml

### 346d034 (2025-06-16)

Update update_changelog.yml

### 2ea0ac4 (2025-06-16)

Introduce importlib.resourses in multiple modules to improve file path management;  Fix the module import path in the task manager.

## V2.1.5

### 934f0fa (2025-06-16)

Add dependency descriptions for the Scipy version;  Fixed missing example 2 in the examples section.

### 31087de (2025-06-16)

Update version to 2.1.5.

### 3edd170 (2025-06-16)

Added the function of automatically updating CHANGELOG; Import configuration and data files through importlib.resosourced to fix file read errors in the pypi distribution package.

## V2.1.4

### ad5c1d7 (2025-06-13)

Optimize the packaging behavior when building pypi distribution packages to make them easier to use

## V2.1.3

### d503641 (2025-06-11)

Updata version to 2.1.3

## V2.1.2

### 1befcf7 (2025-06-09)

Implement centralized management of version numbers and automatic synchronization of multiple configuration files to ensure consistency and reliability in the construction process.

## V2.1.1

### bde5189 (2025-06-09)

Refactoring the project structure, configuring packaging parameters, and modifying sub process call logic to address the issue of module path failure in PyPI distribution packages;  To modify VASP optimization steps in the workflow: 1  Rough optimization of limiting cell shape 2. Fine optimization of limiting cell shape 3. Final optimization without cell constraints

### bb0d853 (2025-05-30)

Added usage and configuration examples in the project root directory. Added permission items in the CI Build workflow to enhance security. Added parameters to the example resources.yaml file to specify JOB_NAME to optimize the readability of jobs.

### 80a3e3d (2025-05-23)

Add template configuration files and corresponding usage document in the config folder under the root directory

### 7f383b0 (2025-05-21)

Adjust the installation method of the code, use git clone and pip install - e. commands to install the source code, and continue to optimize the use of code installed using distribution packages in the future.  Correspondingly updated the version number and the documentation content of README.md.

### 1d0d5fc (2025-05-16)

Modification of conda package build yml file.

### 83f25cb (2025-05-16)

Modification of conda package build yml file.

### 5540449 (2025-05-16)

Remove the flake8 installation in conda package construction.

### 01af54c (2025-05-16)

Update information in README.md

### cb7dcb0 (2025-05-15)

Ignore the big-size dist files

### 1ff9020 (2025-05-13)

Update README.md and modified the yml file for github action of conda package build

### 01f2095 (2025-05-13)

Modified yml file for github actions

### 90bfd07 (2025-05-13)

Modified yml file for Github actions.

### 6f29d21 (2025-05-13)

After machine learning potential optimization and structure filtering, CSV files were added to summarize the sequence number, density, and energy of the filtered structures, making it easier to visualize the interface.

### f2a8abc (2025-05-09)

Modified the yml file for github actions

### b5d1bcd (2025-05-09)

Merge branch 'main' of https://github.com/Bagabaga007/ion_CSP

### bfec475 (2025-05-09)

Significantly optimized the program logic of the interactive entrance and fixed a large number of potential bugs. Integrate pagination display function to reduce code duplication. Add unit testing modules for this interactive entry program.

### 30c455b (2025-04-25)

Create SECURITY.md

### 070c86f (2025-04-25)

Add unit testing module for task_manager.

### 72ccfad (2025-04-25)

Remove torchvision package dependencies to allow pip to attempt to solve the dependency conflict.

### 049d915 (2025-04-25)

Fix the bug in environment.yml file

### 3866521 (2025-04-25)

Adjust the depencies installation order

### ff92e05 (2025-04-25)

Change some certain packages installation way to pip installation.

### 24832ea (2025-04-25)

Remove invalid channel and adapt the mixed installation method.

### c2a01ee (2025-04-25)

Update the corresponding information yml to resolve the conda environment configuration actions in Github

### 0675303 (2025-04-25)

Add conda environment configuration

### b91ee5c (2025-04-25)

Merge branch 'main' of https://github.com/Bagabaga007/ion_CSP

### 15c4628 (2025-04-25)

Significantly optimized the logging system and task management of the interactive program entrance.  The specific functions implemented include: real-time process monitoring (PID tracking), automatic symbolic linking of log files, process security termination and resource cleaning, log pagination browsing (10 entries/page), module filtering (CSP/EE), and soft link parsing to display the actual path.  Greatly optimized the README.md file, providing bilingual support in both Chinese and English that is more in line with Python project specifications.

### 7b1752b (2025-04-23)

Create python-package-conda.yml

### 0cf8d07 (2025-04-23)

Merge branch 'main' of https://github.com/Bagabaga007/ion_CSP

### ebf54e3 (2025-04-23)

Unified the interactive interface between shell and Python versions, and uploaded distribution files to Pypi

### 1cbba7e (2025-04-23)

Create python-publish.yml

### 98f7382 (2025-04-22)

Added Python version of interactive main function entry and corresponding app files.

### f034fbe (2025-04-21)

1. Improve the dockerfile to ensure smooth operation inside the container; 2. Added a terminal interactive entrance for the program, supporting both Linux terminals and Docker environments, supporting runtime experience evaluation and ion crystal structure prediction modules, and able to capture the PID of Python programs and link logs for easy monitoring of task status and results, as well as task killing. 3. Optimize the task step logic of the EE module to avoid possible redundant Gaussian calculations, and provide batch update parameters for the config. yaml configuration file in the combined folder. 4. Generate CSV files for echo information during the structure generation stage, saving the structure generation information of each space group and the exception types when pyxtal generation fails. At the same time, based on the results of phonopy symmetry processing, remove the double atom structure generated by pyxtal and update the CSV file information.

### d079b70 (2025-04-11)

After successfully completing the task using the dpdispatcher module, delete the corresponding folder for submission to save space.

### 9ddb0c4 (2025-04-11)

Change the version number to 2.0.0.

### c367bc3 (2025-04-09)

Fully automated EE workflow

### f8e6c73 (2025-04-08)

Fully automated ion CSP workflow.

### c4400f0 (2025-04-02)

Delete 3_postprocessing directory

### 380eedb (2025-04-02)

Delete 2_generation directory

### 05931e7 (2025-04-02)

Delete 1_preparation directory

### a22b9e8 (2024-12-23)

ok

### 7f6d3b1 (2024-12-23)

ok

### c13cd0c (2024-12-20)

ok

### 1a2b2d5 (2024-12-19)

ok

### fd404eb (2024-12-19)

OK

### 2d8aafd (2024-12-17)

ok

### 7fbfd27 (2024-12-16)

ok

### a0b84fc (2024-12-16)

ok

### 9878e9d (2024-12-16)

ok

### b07065c (2024-12-16)

ok

### 68b6b0a (2024-12-16)

ok

### f6a30b0 (2024-12-14)

ok

### 0e434f6 (2024-12-14)

ok

### 2bef3e2 (2024-12-12)

committed
