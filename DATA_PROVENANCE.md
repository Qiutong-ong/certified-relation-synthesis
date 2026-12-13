# Data and dependency provenance

The benchmark reconstructs 512 grayscale 7x7 patches using scikit-image 0.26.0 (`camera`, `coins`, `moon`, `page`, `text`, `chelsea`, `astronaut`, `coffee`), 64 per image, NumPy seed 992. Upstream provenance and image-specific licensing: https://scikit-image.org/docs/0.26.x/api/skimage.data.html . Images and reconstructed patch arrays are not included in the distribution and are not relicensed. `prepare_data.py` retrieves them through the upstream package APIs. Some installations may require internet access to download samples.

Frozen linear kernels, experiment outputs, serialized relations and CSV/log evidence originate in the research pipeline. The benchmark includes constructed kernels, generated probe inputs and simulated bounded noise. The dependencies listed in `requirements.txt` are installed separately, under their own licenses.

The v0.3 experiments use the same patch generator. The public release includes frozen kernels, promoted relation parameters, and numerical traces and audits. Generate the photo patches locally with `python prepare_data.py` and copy the resulting `test_patches.npz` into `crs_v03/` before reproducing v0.3. The individual upstream images retain their source terms.

## v0.5 evaluation

The repository contains experiment metrics and expression text. Input tables are downloaded separately by `python -m crs_v05.download DATA` using the SHA-256 list in crs_v05/inputs.json. The PMLB source is [Epistasis Lab, PMLB](https://github.com/EpistasisLab/pmlb), using AI Feynman equation samples (Udrescu and Tegmark, 2020). Include all file stems starting with feynman_I_, feynman_II_ or feynman_III_ in the pinned list.

UCI Machine Learning Repository downloads are subject to the terms and author attributions on the original dataset pages:

- [Combined Cycle Power Plant](https://archive.ics.uci.edu/dataset/294) and [Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165).
- [Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291) and [Energy Efficiency](https://archive.ics.uci.edu/dataset/242).
- [Gas Turbine CO and NOx Emission](https://archive.ics.uci.edu/dataset/551) and [Wine Quality](https://archive.ics.uci.edu/dataset/186).

PySR, SymbolicRegression.jl and scikit-learn are optional benchmark dependencies under their respective licenses.

Additional generalization checks use [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275), [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374) and [Yacht Hydrodynamics](https://archive.ics.uci.edu/dataset/243). See the dataset pages for author credits and terms. The download manifest pins the ZIP files. The repository includes the evaluation code and numerical scores.
