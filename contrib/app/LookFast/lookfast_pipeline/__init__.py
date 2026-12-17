"""
lookfast_pipeline — object-oriented, checkpointed driver for LookFast processing.

Replaces ``lookfast_main_VCLI_argparse.py`` / ``lookfast_main_batch_select.py`` (left untouched as
reference). Start with ``README.md`` in this folder.

Layers
------
``config``  settings files -> typed :class:`LookFastConfig` (pure stdlib)
``core``    paths, checkpoints, Stage base class, registry, scenarios, pipeline runner (pure stdlib)
``stages``  one thin wrapper per processing section; heavy imports happen lazily inside them
``cli``     ``run / plan / status / reset / stages / batch`` commands
"""

__version__ = "0.1.0"
