# Q-Fault • Quantum machine learning for hydraulic pump leakage
Quantum Computing Virtual Internship • Project 20 • Difficult

## 1. Can a quantum circuit help detect pump leakage?
A hydraulic pump can leak internally while the system is still running. This project uses flow measurements to classify leakage during the current cycle. The test asks whether a classifier can still detect leakage when the cooler operates at a setting absent from training.

## 2. One minute of sensor data becomes four numbers
The UCI hydraulic test rig recorded 2,205 cycles. Each cycle contains 600 FS1 flow readings. The pilot uses their mean and standard deviation. The four-qubit experiment adds the minimum and maximum. The pump label groups weak and severe leaks together. A leak-free label says nothing about other components.

## 3. The circuit encodes flow statistics as angles
![Four-qubit circuit](results/Quantum_Circuit.png)

Hadamard gates prepare superposition. Phase gates encode input values. Two controlled-X gates around a phase rotation let pairs of features interact. Each angle comes from a scaler fitted on the training set.

## 4. Two quantum methods use the circuit differently
QSVC compares two cycles by encoding one and reversing the encoding of the other. The probability of measuring all zeros estimates their similarity. A classical SVM uses this similarity to separate classes. VQC instead uses adjustable rotations. COBYLA changes the angles to reduce errors on labelled examples.

## 5. The implementation uses Python and Qiskit
Google Colab runs Python, NumPy, pandas, scikit-learn and Qiskit Machine Learning. Qiskit Aer simulates noise. Matplotlib produces the figures.

```python
# Encode four flow statistics on four qubits
feature4 = zz_feature_map(feature_dimension=4, reps=1, entanglement="linear")
# Use exact simulated state overlaps as the SVM kernel
k = FidelityStatevectorKernel(feature_map=feature4)
clf = QSVC(quantum_kernel=k)
# Predict leakage on the cooler setting held out from training
guess = clf.fit(features, y[tr]).predict(held)
```

The accompanying QFault.ipynb contains the complete executable source.

## 6. Identical inputs passed the circuit check
![Kernel matrix](results/Quantum_Kernel_Heatmap.png)

The two-qubit pilot returned 00 in 1,024 of 1,024 shots for an identical input pair. Different inputs returned 00 in 506 shots for the example pair. In the four-qubit heatmap, the bright diagonal shows each cycle compared with itself. The dashed lines separate the two classes.

## 7. The pilot gave a promising but incomplete result
On 30 balanced test cycles, QSVC caught 8 of 15 leaks, VQC caught 4 and the default SVM caught 3. Adding two flow features and two qubits raised QSVC detections to 10. Both changes happened together, so the improvement cannot be attributed to qubit count alone.

## 8. Random Forest led across three cooler settings
![Validation](results/Model_Performance_Comparison.png)

Each round held out one cooler setting and used 200 training cycles and 100 test cycles. Random Forest averaged 91.33% accuracy, followed by SVM with C=10 at 89.33%, QSVC at 75.67% and default SVM at 75.33%.

## 9. Higher leak detection came with more false alarms
Across 300 test predictions, QSVC missed 24 leaks and raised 49 false alarms. Default SVM missed 54 leaks and raised 20 false alarms. QSVC made one more correct prediction overall. An inspection team would need to weigh the cost of missing a leak against unnecessary checks.

## 10. Noise affected similarity scores more than predictions
![Noise results](results/QFault_Noise.png)

The two-qubit pilot used 2,048 shots per comparison, a 0.015 CX depolarizing parameter and 3% symmetric readout errors. The training kernel stayed fixed. Across three seeds, mean absolute similarity error rose from about 0.0055 to 0.0705. The noisy classifier got 23, 24 and 23 of 30 predictions right. One extra correct result in one run gives little evidence of improvement.

## 11. Further testing needs independent machines
The quantum classifiers ran successfully on simulated circuits. The strongest classical model performed better. The balanced samples came from one rig and may contain correlated cycles. The next experiment should use a second rig, repeat sampling and hold the input features fixed when comparing circuit designs.

## 12. Sources and acknowledgement
UCI Condition Monitoring of Hydraulic Systems, Helwig, Pignanelli and Schütze, DOI 10.24432/C5CW21, CC BY 4.0. Flow features and binary labels derived from the supplied records. Quantum Computing Projects Handbook, Project 20. Qiskit Machine Learning and Qiskit Aer. ChatGPT assisted with code, simulations, verification and writing.
