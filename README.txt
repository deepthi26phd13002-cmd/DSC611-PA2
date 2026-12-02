DSC611 Programming Assignment 2 (PhD) - Deepthi R Babu, 2026PHD13002
Topic: predicting the Pareto-front rank class of DTLZ2 solutions (NSGA-II archive), with a GNNAEA-style GCN baseline.

Files
- 2026PHD13002_DeepthiRBabu_DSC611_PhD_PA2.ipynb : executed notebook (run top to bottom)
- generate_dtlz_dataset.py : dataset generator (seed 2026); gcn_numpy.py : NumPy GCN baseline
- dtlz2_nsga2_archive.csv : the dataset (1,260 rows)
- 2026PHD13002_DeepthiRBabu_DSC611_PhD_PA2_Report.pdf / .docx : report

How to run (Colab): upload the notebook, Runtime > Run all. The notebook writes the two .py files itself and generates the CSV if it is missing (a few seconds). Total run time about 7 minutes.
Libraries: Python 3.13, numpy, pandas, scikit-learn 1.9, scipy, matplotlib (no PyTorch needed).
Dataset link / reference papers: see the report (Section 3 and References). Baseline paper: Wang, Wang, Jin and Rueckert, IEEE CEC 2024, doi 10.1109/CEC60901.2024.10612194.
