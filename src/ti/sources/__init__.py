"""Data sources: ``bank`` — export of the bank's customer history (manifest + files).

There is no synthetic data in the core: the generator is a separate project ``datalab/``
(``python -m datalab.synth``); it writes a directory in upload form, accepted by ``ti bootstrap``
and ``ti datasets commit``."""
