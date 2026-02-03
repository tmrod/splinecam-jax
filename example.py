import numpy as np

import jax.numpy as jnp
import jax.random as jr
import jax
import equinox as eqx

from splinecam import SplineCamModelWrapper, SplineCamVisualizer

import matplotlib.pyplot as plt

# represent domains
in_dim = 2

xs = 1.*jnp.linspace(-1, 1, 256)
X = jnp.array(jnp.meshgrid(xs, xs, indexing='ij')).transpose(1, 2, 0)

corners = np.array([[-1.,-1.],
                    [-1.,1.],
                    [1.,1.],
                    [1.,-1.]]) * 1.

# model
key = jr.PRNGKey(1776)

width = 1000

class NN(eqx.Module):
    layers: list
    
    def __init__(self, key, width=16):
        key1, key2, key3, key4, key5, key6 = jax.random.split(key, 6)
        self.layers = [
            eqx.nn.Linear(in_features=in_dim, out_features=width, key=key1),
            jax.nn.relu,
            # eqx.nn.Linear(in_features=width, out_features=width, key=key2),
            # jax.nn.relu,
            # eqx.nn.Linear(in_features=width, out_features=width, key=key3),
            # jax.nn.relu,
            # eqx.nn.Linear(in_features=width, out_features=width, key=key4),
            # jax.nn.relu,
            eqx.nn.Linear(in_features=width, out_features=2,
                          use_bias=True, key=key6),
        ]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

nn = NN(key, width)

# spline it up, scotty
nn = SplineCamModelWrapper(nn)

cam = SplineCamVisualizer()
cam.set_bounding_polytope(corners)

maxdepth = len(nn.preacts(corners[0]))
T = lambda x: x # transformation from R^2 to nn-input

print('starting splinecam')
cam.populate(nn, T, maxdepth=maxdepth, db=False)
print('done')

# plotting
plt.switch_backend('cairo')
fig, ax = plt.subplots()
cam.draw(ax, zs=list(range(maxdepth)),
         edge_color='black',
         edge_pen_width=0.001)
ax.set_aspect('equal')
ax.axis('off')
plt.savefig('figs/cam.png')
plt.gcf().clear()
plt.close('all')
