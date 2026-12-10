# Data and dependency provenance

The benchmark reconstructs 512 grayscale 7x7 patches using scikit-image 0.26.0 (`camera`, `coins`, `moon`, `page`, `text`, `chelsea`, `astronaut`, `coffee`), 64 per image, NumPy seed 992. Upstream provenance and image-specific licensing: https://scikit-image.org/docs/0.26.x/api/skimage.data.html . Images and reconstructed patch arrays are not included in the distribution and are not relicensed. `prepare_data.py` retrieves them through the upstream package APIs. Some installations may require internet access to download samples.

Frozen linear kernels, experiment outputs, serialized relations and CSV/log evidence originate in the research pipeline. The benchmark includes constructed kernels, generated probe inputs and simulated bounded noise. The dependencies listed in `requirements.txt` are installed separately, under their own licenses.

The v0.3 experiments use the same patch generator. The public release includes frozen kernels, promoted relation parameters, and numerical traces and audits. Generate the photo patches locally with `python prepare_data.py` and copy the resulting `test_patches.npz` into `crs_v03/` before reproducing v0.3. The individual upstream images retain their source terms.
