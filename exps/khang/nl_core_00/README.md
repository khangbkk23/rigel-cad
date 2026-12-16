# exps/khang/nl_core_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_core_00/core.py`

```text
A minimal, auditable self-modifying Nested Learning memory.

The fast state is a linear associative memory W.  The slow state C is itself
an associative memory which maps the current key and the fast residual norm to
the learning-rate and retention logits.  C is updated through the consequence
of the differentiable fast update, so the slow state is causally connected to
the fast trajectory.  No history is retained.

This is a project mapping of the linear DGD/self-referential recurrence in
Nested Learning Eq. 7 and the control-generating memories in VisionHOPE; it is
not a reproduction of the full HOPE language model.
```
