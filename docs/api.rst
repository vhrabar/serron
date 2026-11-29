API reference
=============

Everything below is also importable from the top-level ``serron`` package, for example ``serron.erosion`` and
``serron.Erosion2d``.

Functional operators
--------------------

.. currentmodule:: serron.functional

.. autofunction:: erosion
.. autofunction:: dilation
.. autofunction:: opening
.. autofunction:: closing
.. autofunction:: gradient
.. autofunction:: top_hat
.. autofunction:: black_hat
.. autofunction:: reconstruction_by_dilation
.. autofunction:: reconstruction_by_erosion

Learnable layers
----------------

.. currentmodule:: serron.modules

.. autoclass:: Erosion2d
   :members: forward, reset_parameters
   :no-show-inheritance:
.. autoclass:: Dilation2d
   :members: forward, reset_parameters
   :no-show-inheritance:
.. autoclass:: Opening2d
   :members: forward, reset_parameters
   :no-show-inheritance:
.. autoclass:: Closing2d
   :members: forward, reset_parameters
   :no-show-inheritance:

Structuring elements
--------------------

.. automodule:: serron.structuring_element
   :no-members:

.. currentmodule:: serron.structuring_element

.. autofunction:: square
.. autofunction:: cross
.. autofunction:: disk
.. autofunction:: diamond
.. autofunction:: from_tensor

Enumerations
------------

.. currentmodule:: serron.enums

.. autoclass:: BorderMode
   :members:
   :undoc-members:
   :no-show-inheritance:
.. autoclass:: Operation
   :members:
   :undoc-members:
   :no-show-inheritance:

Tuning
------

.. currentmodule:: serron

.. autofunction:: calibrate
.. autofunction:: autotune
