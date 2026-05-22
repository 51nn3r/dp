import weakref

from torch import nn


class PatchGuard:
    def __init__(self):
        self._active: weakref.WeakKeyDictionary[nn.Module, str] = weakref.WeakKeyDictionary()

    def acquire(self, model: nn.Module, patch_name: str) -> None:
        current = self._active.get(model)
        if current is not None:
            raise RuntimeError(
                f"model already has active patch {current!r}; cannot acquire {patch_name!r}"
            )

        self._active[model] = patch_name

    def release(self, model: nn.Module, patch_name: str) -> None:
        current = self._active.get(model)
        if current is None:
            raise RuntimeError(
                f"cannot release patch {patch_name!r}: no active patch on model"
            )
        if current != patch_name:
            raise RuntimeError(
                f"cannot release patch {patch_name!r}: active patch is {current!r}"
            )

        del self._active[model]

    def is_patched(self, model: nn.Module) -> bool:
        return self._active.get(model) is not None