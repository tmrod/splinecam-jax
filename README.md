# SplineCam in JAX

Implementation of [SplineCam](https://imtiazhumayun.github.io/splinecam/) in [JAX](https://github.com/jax-ml/jax) using the [Equinox](https://docs.kidger.site/equinox/) library.

## Instructions

Class can be found in `splinecam.py`, and an example of its use can be found in `example.py`. Documentation forthcoming, but the rough idea is to provide a wrapper that replaces every activation function in a PyTree with a modified version that returns the same value, but appends its input to a global variable at the same time. What this does is give us a list of pre-activation embeddings of a given input in lexicographic order. This allows for the use of non-sequential architectures (DAG-shaped, that is).

This should not be considered "working" code -- very much a work in progress, but the use of JAX (and in particular Equinox) seems to have a lot of potential for a clean, flexible implementation.
