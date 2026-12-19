# Project 20: Quantum Machine Learning Classifier (VQC & Quantum Kernel SVM)

**Difficult · Quantum Computing Virtual Internship · Alliance University · AIML**

Can a quantum circuit learn patterns that a straight line misses? The first part tests classifiers on two synthetic datasets and two classes of Wine. The second part applies the same ideas to detecting internal hydraulic pump leakage.

## Run the project

Open the [complete notebook](Project20_QFault.ipynb) in [Google Colab](https://colab.research.google.com/github/ramyashreenagaraj17-hub/Q-Fault-Quantum-Machine-Learning/blob/main/Project20_QFault.ipynb) with a fresh CPU runtime. The saved outputs are available without running it. Select Runtime → Run all to regenerate the results. The hydraulic section downloads the UCI archive (about 74 MB) or reads a local data.zip. No hardware credentials are needed.

For the handbook benchmarks alone, use Python 3.12 in this directory.

```bash
python -m pip install -r requirements.txt
python main.py
python validate.py
```

The saved results are in the repository root. A fresh run of the Python scripts writes new files to `results/`. Run `main.py` before `validate.py`.

## Test accuracy

| Model | moons | circles | wine |
|---|---|---|---|
| Linear SVM | 93.3% | 53.3% | 93.9% |
| Projected kernel | — | — | 72.7% |
| QSVC | 80.0% | 76.7% | 84.8% |
| RBF SVM | 100.0% | 100.0% | 97.0% |
| VQC | 66.7% | 83.3% | 48.5% |

On Circles the linear SVM got 16/30 right. The RBF SVM got 30/30, QSVC 23/30 and VQC 25/30. A curved boundary helps on concentric rings. The VQC loss fell during training on Wine, yet the classifier got just 16/33 test predictions right. Training loss alone cannot establish generalization. The simulator timings include Python overhead and cannot show hardware speedup.
On Wine, the four-qubit fidelity kernel classified 28 of 33 examples correctly. The projected kernel classified 24 of 33 correctly. Local measurements did not improve accuracy on this split.

For each synthetic dataset, the split was 90 training and 30 test samples. Wine used 97 training and 33 test samples from classes 0 and 1. The projected kernel experiment applies only to Wine. The table reports measured scores from one stratified split at seed 42. Handbook scores are examples. They are sensitive to feature scaling, circuit settings and sampling.

## How to inspect the evidence

- [Model results](scores.csv) include F1, correct counts and elapsed prediction time divided by test size. Timing includes quantum feature evaluation when applicable and varies with machine load.
- [Measurement counts](counts.csv) compare the first Moons sample with itself (column 0) and the next sample (column 1). The circuit applies a ZZ feature map then the inverse of the comparison map. The probability of 00 estimates similarity.
- Training matrices use Qiskit's default positive semidefinite correction. Each kernel archive stores training and test matrices, labels and uncentered alignment with the signed label outer product. The heatmaps sort samples by class for display.
- COBYLA can stop before its 150-evaluation limit. Each loss trace records objective calls. The learned rotation angles are in the weights files.
- [Aer noise results](noise.csv) use 2,048 shots per pair. The mean self-similarity fell to 0.863 with CX and readout errors. Dividing pair scores by the geometric mean of the two self-scores restored the diagonal and recovered one correct prediction. This separate SVM used raw sampled kernels with mirrored entries. The main QSVC used 1,024 shots and Qiskit preprocessing. The two clean scores can differ.
- [VQC noise results](vqc_noise.csv) reuse the trained two-qubit model. Only inference is noisy. Classical SVMs do not execute quantum gates.

![Moons decision regions](moons_boundaries.png)
![Circles decision regions](circles_boundaries.png)
![Wine kernel](wine_kernel.png)
![Moons loss](moons_loss.png)
![Noise test](noise.png)

## Feature scaling follow-up

[Angle scaling](scale.csv) compares four scales by three-fold validation within the training data. Exact overlaps at the selected scales yielded 30/30 on Moons, 27/30 on Circles and 29/33 on Wine. This exploratory follow-up reused previously inspected test splits. Each validation fold fits its own transformations.

## Industrial application

Q-Fault used 60 seconds of flow per cycle. Across three cooler settings QSVC found 126 of 150 leaks and raised 49 false alarms. The default SVM found 96 and raised 20. Random Forest led with 91.33% mean accuracy. These tests used one rig and simulated circuits. They cannot establish a hardware speedup or field reliability.

![Hydraulic model comparison](Model_Performance_Comparison.png)

## Sources and assistance

- Quantum Computing Projects Handbook, Project 20, pp. 96–103.
- [Qiskit Machine Learning](https://github.com/qiskit-community/qiskit-machine-learning), [Aer](https://github.com/Qiskit/qiskit-aer), [scikit-learn datasets](https://scikit-learn.org/stable/api/sklearn.datasets.html).
- [UCI Wine](https://doi.org/10.24432/C5PC7J) and [UCI Condition Monitoring of Hydraulic Systems](https://doi.org/10.24432/C5CW21), Helwig, Pignanelli and Schütze for the hydraulic dataset. Data licensed under CC BY 4.0. Wine is filtered and transformed. Hydraulic labels combine weak and severe leaks.
- ChatGPT assisted with code, simulation runs, result checks and documentation.
