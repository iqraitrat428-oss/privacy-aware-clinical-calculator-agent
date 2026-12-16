# A Privacy-Aware AI Agent for Clinical Calculators

Code, registry and enriched data for the paper *A Privacy-Aware AI Agent for Clinical Calculators (MCP and Small Language Models)*.

A small language model (SLM) running on local hardware reads a clinical note, selects a calculator, and extracts its parameters. The calculation is then done either by the model itself (baselines) or by deterministic calculator code called through a Model Context Protocol (MCP) server (proposed pipeline). Each stage is scored separately, and end-to-end accuracy is reported over all samples.

"Privacy-aware" is used in a narrow sense only: **data locality**. Patient text is processed on site and is not sent to an external service. Privacy was not evaluated beyond this design property (no threat model, no audit of logs or network traffic, no prompt-injection test).

This is a benchmark study. The results do not show clinical effectiveness or safety.

## Six configurations (one notebook each)

| Notebook | Configuration | Who computes the answer |
|---|---|---|
| `notebooks/01_mcp_pipeline.ipynb` | MCP (proposed); one notebook for MedCalc-Bench, ABACUS212 and ABACUS409 | calculator code on the MCP server |
| `notebooks/02_zero_shot_direct.ipynb` | Zero-Shot Direct | the SLM |
| `notebooks/03_zero_shot_cot.ipynb` | Zero-Shot Chain-of-Thought | the SLM |
| `notebooks/04_one_shot_cot.ipynb` | One-Shot Chain-of-Thought | the SLM |
| `notebooks/05_tool_calling.ipynb` | Tool Calling | calculator code, called directly (no registry, no MCP) |
| `notebooks/06_rag_ci.ipynb` | RAG + Code Interpreter | Python code written by the SLM and run locally (10 s limit) |

Every notebook has a **Configuration** cell (dataset, model, paths) and an **Evaluation protocol** section that states the metrics, denominators, thresholds, decoding settings and error rules used by that notebook. The prompts are listed in Appendix A of the paper.

## Repository layout

```
notebooks/                 six notebooks (one per configuration)
registry/
  mcp_registry_68.json     MCP registry, 68 calculators
calculators.zip            calculator implementations (unzip to get calculators/)
data/enriched/
  abacus212_dataset.csv    ABACUS212 (212 samples, enriched)
  abacus409_dataset.csv    ABACUS409 (397 usable samples, enriched)
requirements.txt
```

MedCalc-Bench (1,100 test samples, 55 calculators) is not redistributed here: take it from its original source and put the CSV in `data/`. Across the three datasets the registry has 68 calculators, which follow standard published formulas.

## Setup

```
pip install -r requirements.txt
unzip calculators.zip
```

A CUDA GPU is required (models are loaded in 4-bit NF4). Gated models need `HF_TOKEN` in the environment (for example a Kaggle secret). No token is stored in the notebooks. The package versions in `requirements.txt` are not pinned, and the exact versions used for the reported runs were not recorded.

Example Configuration cell:

```
DATASET_NAME      = 'abacus212'
DATASET_FILE      = 'data/enriched/abacus212_dataset.csv'
MCP_REGISTRY_FILE = 'registry/mcp_registry_68.json'   # MCP notebook only
CALCULATORS_DIR   = 'calculators/'                    # MCP notebook only
MODEL_ID          = '<hugging-face-model-id>'
```

| Setting | Meaning |
|---|---|
| `DATASET_NAME` | label used in the output folder (MCP notebook: `abacus212`, `abacus409` or `medcalc`) |
| `DATASET_FILE` | dataset CSV. Needed fields: calculator name, category, patient note, question, relevant entities (ground-truth parameters), ground-truth answer, lower limit, upper limit. The baselines map common column names automatically (`MANUAL_COLUMN_OVERRIDE` for unusual ones) |
| `MODEL_ID` | Hugging Face id of a chat model that fits the GPU in 4-bit |
| `CALCS_DIR` | `calculators/` folder (contains `name_to_python.json`; Zero-Shot Direct, Tool Calling, RAG + CI) |
| `MCP_REGISTRY_FILE`, `CALCULATORS_DIR` | MCP notebook only |
| `FUZZY_CUTOFF_CALCULATOR`, `FUZZY_CUTOFF_PARAMETER` | fuzzy-matching cutoffs of the normalizers (same values in all notebooks, see below) |

Results are written to `results/<configuration>_<dataset>_<model>/`.

**MCP notebook (`01_mcp_pipeline.ipynb`).** It contains the three datasets as three blocks. Its Configuration cell has only two settings: `RUN_DATASET` (`'medcalc'`, `'abacus212'` or `'abacus409'`) and `CONFIG_MODEL_ID` (Hugging Face model id). Only the cells of the chosen dataset run; the blocks of the other datasets are skipped. The notebook looks for its input files by name, in the Kaggle input folder, in `/content` or in the current folder: `mcp_registry_v3*.json` (the registry; in this repository `registry/mcp_registry_68.json`, so copy or rename it), `calculators_complete_FIXED.zip` (the calculators; in this repository `calculators.zip`, so copy or rename it), and `medcalc_bench_dataset.csv`, `ABACUS212.csv` or `ABACUS409.csv`. If a file is missing, the block stops with a message. A failing sample is logged and counted as wrong, and the run continues; partial files are saved every 25 samples. The output folder contains the summary, category-wise, calculator-wise and parameter-wise tables, the per-sample file and the error analysis.

## Metrics

N is the number of samples. S is the set of samples whose selected calculator equals the ground-truth calculator. E is the set of samples in S whose ground-truth parameters were all extracted correctly. A final answer is correct when it lies in the dataset interval [lower limit, upper limit].

| Metric | Formula | Note |
|---|---|---|
| CSA, calculator selection accuracy | `\|S\| / N` | all N samples in the denominator; an output without a usable calculator name, a malformed output, or one that cannot be normalized counts as a failure |
| PEA, parameter extraction accuracy | matched parameters / ground-truth parameters, over the samples in S | scored per parameter |
| CCA, calculator calculation accuracy | `\|C\| / \|D\|` | D = S for all six pipelines; in MCP the server runs the calculator on every correctly selected sample (all of S), also when a parameter was extracted wrongly, so that a wrong parameter can still give a correct final answer; a sample whose call cannot be executed (no valid arguments, technical failure) counts as wrong |
| E2E, end-to-end accuracy | `\|C\| / N` | C = samples with the correct calculator and a correct final answer; failures at any stage count |

CSA, PEA, CCA and E2E use the same definitions and denominators in all six pipelines. The notebooks compute E2E exactly from the per-sample results (`per_sample_evaluation.csv` in the baseline notebooks, `per_sample_MCP_<dataset>.csv` in the MCP notebook); E2E = CSA x CCA / 100 for every pipeline.

### Numeric matching rule (all six notebooks)

Used for parameter extraction (PEA) in every notebook: if the ground-truth value is a whole number, the extracted value must be within 1% relative difference; if it has decimals, the absolute difference must be at most 0.01; if the ground truth is 0, the extracted value must be below 0.01 in absolute value. A small epsilon (1e-9) avoids floating-point effects. Dosage fields need the same drug name and a dose that satisfies the same rule (the MCP notebook uses exactly this rule, with no separate dosage tolerance). Dates and categorical values must match exactly after normalization.

## Error taxonomy (Table 4 of the paper)

Every incorrect sample is assigned by deterministic rules to eight types, identical in all notebooks (cell *Error taxonomy*). The extraction rules are applied in the order listed.

| Type | Counted | Denominator | Rule |
|---|---|---|---|
| Formula Error | per sample | N | selected calculator differs from the ground truth, or no valid calculator is returned |
| Missing Variables | per parameter | ground-truth parameters of the scored samples | a required parameter is absent from the extracted set |
| Demographic Adjustment Failure | per parameter | same | the mismatched parameter is age, sex/gender or race/ethnicity |
| Unit Conversion Error | per parameter | same | ratio within 3% of a known conversion factor, or the Celsius/Fahrenheit relation |
| Clinical Misinterpretation | per parameter | same | several parameters of the same sample are wrong and none of the rules above applies |
| Incorrect Variable Extraction | per parameter | same | a single parameter of the sample is wrong and none of the rules above applies |
| Rounding Error | per sample | E | answer outside the accepted interval by no more than tau (0.05 for answers with at most one decimal, 0.005 for two decimals) |
| Arithmetic Error | per sample | E | calculator and all parameters correct, answer outside the interval, no rounding case |

Rounding and Arithmetic errors are only assigned to samples in E. The notebook saves each count, the denominators, the count per 100 samples and the percentage of its own denominator in `error_summary.json`. These rules are an operationalization of the framework of Wang et al. (2025). To check them, a stratified random sample of 100 errors from the pipeline runs (14 to 16 per error type) was reviewed by one clinician, who did not see the label assigned by the rules; the agreement with the labels of the rules is 79% (Section 4.3 of the paper). Technical failures of the MCP calculator call are wrong in CCA but are not one of the eight types (they are counted separately as `technical_errors`).

## Output normalization (PHONA)

PHONA-S (selection output) and PHONA-E (parameter output) are rule-based normalizers, not language models. They use string matching, fuzzy matching against the list of known tools or registry names, unit and number parsing, and synonym maps. They never see the ground truth. Fuzzy matching (`difflib.get_close_matches`) is used only to map an alternative name to a name that exists in the tool list or registry: cutoff `FUZZY_CUTOFF_CALCULATOR = 0.85` for calculator names and `FUZZY_CUTOFF_PARAMETER = 0.88` for parameter names in the baselines. It is not used to replace the calculator or parameter the model chose with a different one. Over the 21 MCP runs (11,963 samples), PHONA-S changed the calculator name returned by the model in 3,024 samples: in 2,692 of them a wrong raw name became the correct registry name, in 332 the name stayed wrong, and in none did a correct raw name become wrong. The accuracy of the MCP pipeline with and without the normalizers is reported in the paper (Appendix D).

Some fallbacks are executor-level and use looser cutoffs (for example 0.5 and 0.8 when the tool executor of Zero-Shot Direct and Tool Calling formats inputs, and 0.5 / 0.6 for categorical values in the MCP server). They are listed in the *Evaluation protocol* section of the notebooks.

## MCP registry and server

`registry/mcp_registry_68.json` has one entry per calculator, written from the standard definition of the calculator (not from a dataset):

| Field | Content |
|---|---|
| `calculator_name`, `category` | name and category (lab test, physical, date, dosage, risk, severity, diagnosis) |
| `file_path`, `function_name` | the Python file and function that implement the calculator |
| `required_fields` | one entry per input: `display_name`, `param_key`, `type` (numeric, boolean, categorical, date, special), and optionally `unit`, `values`, `note` |
| `benchmark_question`, `computation_context` | the question text and extra context for the calculator |

The MCP notebook builds one JSON-Schema-style description per calculator from these entries. The server is a Python class that runs in the same process as the client (no network, not deployed). The client calls `list_tools` (returns the name and input schema of every calculator) and `call_tool` (takes the calculator name and the extracted arguments). Before the calculator runs, the server checks every value against the schema and converts its type; it then returns a JSON-RPC-style message with the answer and the list of missing fields, or an error message. The field specification of the selected calculator is also given to the SLM for parameter extraction.

## Reproducibility

| Item | Setting |
|---|---|
| Seed | 42 (Python `random`, NumPy, PyTorch, CUDA) |
| Decoding | greedy (`do_sample=False`), no temperature, top-p or top-k |
| Quantization | 4-bit NF4, double quantization, fp16 compute (bitsandbytes) |
| Hardware used for the timing study | one NVIDIA T4 (16 GB), batch size 1, a fixed subset of 10 queries from each dataset |
| Runs | each configuration was run once |

Prompts follow the same system/user pattern in all six notebooks; only the information given to the model differs. Zero-Shot Direct, Zero-Shot CoT, One-Shot CoT and Tool Calling do not show the parameter names of the calculator to the model. RAG + CI gives retrieved calculator information, and MCP gives the registry entry, as a reference. In `05_tool_calling.ipynb`, `USE_TYPED_FIELD_SCHEMAS = False` (default).

## Differences between the MCP notebook and the baselines

The MCP notebook contains additions that the baseline notebooks do not have, and their separate effect was not measured: dataset-specific disambiguation hints and aliases and ABACUS212 name overrides (selection); samples of calculators with a structural mismatch (ABACUS212: MME, GAD-7, PHQ-9, Steroid Conversion; ABACUS409: GAD-7) count in CSA, are not scored in PEA, and stay in the CCA denominator S as wrong (they are never E2E successes); output-only ground-truth fields are removed before matching; threshold-derived fields are compared through the threshold; the ground truth is converted to the registry unit; categorical fields on the ABACUS datasets are re-extracted as multiple-choice questions; for ABACUS409 a synthetic blood-pressure value is injected for SOFA when only the hypotension flag is present; a diastolic-pressure default is used for CURB-65. They are listed in the *Evaluation protocol* section of `01_mcp_pipeline.ipynb`. Dataset-specific hints are defined inside the notebook, not in the registry file.

In the MCP notebook the patient note is cut to its first 400 characters (MedCalc-Bench) or 1,800 characters (ABACUS212, ABACUS409) in the selection prompt.

Unlike the baselines, the MCP notebook runs the calculator on every correctly selected sample and not only on the samples whose parameters were all extracted correctly. The statements above about the MCP notebook describe the code in this release; the exact input file names and the output file names of the MCP notebook differ from those of the baseline notebooks, as stated in the Setup section.

## Limits

No larger model was run through the pipeline and no several-seed analysis was done. See *Limitations* and *Threats to Validity* in the paper.

## Supplementary results

`supplementary/Supplementary_per_calculator_results.xlsx` gives the per-calculator results of all seven models: end-to-end accuracy pooled over the three datasets with the 95% Wilson confidence interval (sheet *Pooled E2E*), and the counts and CSA, PEA, CCA and E2E per model, dataset and calculator (sheet *By dataset*). Calculators with fewer than 5 samples have wide intervals.

## License

See `LICENSE`.
