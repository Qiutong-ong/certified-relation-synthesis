"""Rebuild the original test panel from scikit-image sample images."""
from experiment import ROOT, np, data, color

def main():
    images = [data.camera(), data.coins(), data.moon(), data.page(), data.text(), data.chelsea(), data.astronaut(), data.coffee()]
    rng = np.random.default_rng(992)
    patches = []
    for im in images:
        im = color.rgb2gray(im) if im.ndim == 3 else im.astype(float) / 255.
        for _ in range(64):
            i = rng.integers(0, im.shape[0] - 7 + 1)
            j = rng.integers(0, im.shape[1] - 7 + 1)
            patches.append(im[i:i+7, j:j+7].ravel())
    np.savez_compressed(ROOT / 'test_patches.npz', patches=np.array(patches))

if __name__ == '__main__':
    main()
