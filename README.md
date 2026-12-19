# Q-Fault
Quantum Computing Virtual Internship • Project 20 • Difficult

Can quantum circuits identify internal pump leakage from a minute of hydraulic flow measurements? This project compares a quantum kernel SVM (QSVC) and a variational quantum classifier (VQC) with classical models, then tests the effect of simulated circuit errors on predictions.

## Run the notebook

1. Open [Google Colab](https://colab.research.google.com/), upload QFault.ipynb and select a fresh CPU runtime.
2. Choose Runtime → Run all. The notebook installs Qiskit and downloads about 74 MB of UCI data into the working directory. No IBM account or device key is needed. If UCI is unavailable, upload the original UCI archive as data.zip.
3. Check the first comparison. An input followed by its own inverse should give 00 in 1,024 of 1,024 ideal shots. Later cells save the scores, validation chart and noise results in the working directory. The results folder contains the reference run.

For local use, create a Python 3.12 environment, install the packages with `python -m pip install -r requirements.txt` and launch `jupyter lab QFault.ipynb`. Skip the first install cell locally. The first run needs internet access. The full dataset is excluded from this repository.

## Results

| Model | Accuracy | Precision | Leak recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | 91.33% | 93.12% | 91.33% | 91.18% |
| SVM with C=10 | 89.33% | 92.71% | 88.00% | 88.99% |
| Quantum SVM | 75.67% | 75.75% | 84.00% | 78.10% |
| Default SVM | 75.33% | 81.82% | 64.00% | 69.58% |

Each row averages three cooler settings. Each round trains on 200 cycles and tests on 100 cycles from the held-out setting. The CSVs store fractions. The two-qubit noise CSV uses percentages for accuracy and recall.

![Model performance](Model_Performance_Comparison.png)

Across 150 leaking and 150 leak-free test cycles, QSVC detected 126 leaks and raised 49 false alarms. The default SVM detected 96 and raised 20 false alarms. That trade-off explains how a substantial recall difference produced only one additional correct prediction. Random Forest led overall.

## Experimental boundaries

The pilot compares two and four flow statistics. The number of qubits and inputs change together. VQC appears only in the two-qubit pilot. The four-qubit kernel heatmap uses training cycles from the last fold. Its diagonal is a circuit check, not evidence of classification accuracy.

The noise experiment keeps the two-qubit training kernel fixed and changes only test similarities. The same 30 test cycles appear in each seed. Repeated shots do not create new observations. This is a simulation on one rig. No claim of hardware advantage or field readiness is supported.

## Sources and assistance

- [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21), Helwig, Pignanelli and Schütze, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The notebook summarizes FS1 and combines weak and severe leakage.
- Quantum Computing Projects Handbook, Project 20. Industrial adaptation of the quantum classifier project.

## Quantum Circuit Architecture

![Quantum Circuit](Quantum_Circuit.png)

## Quantum Kernel Similarity Matrix

![Quantum Kernel](Quantum_Kernel_Heatmap.png)

## Model Validation

![Validation](Validation.png)

## Quantum Noise Analysis

![Quantum Noise](QFault_Noise.png)
- [Qiskit Machine Learning](https://github.com/qiskit-community/qiskit-machine-learning) and [Qiskit Aer](https://github.com/Qiskit/qiskit-aer).
- ChatGPT helped draft code, run simulations, check results and prepare documentation.
