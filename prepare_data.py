import numpy as np
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", version=1, as_frame=False)
X = mnist.data[:6000].astype("uint8")
y = mnist.target[:6000].astype("int64")
np.savez_compressed("data/mnist_subset.npz", X=X, y=y)
print("saved data/mnist_subset.npz", X.shape, y.shape)
