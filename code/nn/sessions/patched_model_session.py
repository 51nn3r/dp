from torch import nn


class PatchedModelSession:
    def __init__(
        self,
        model: nn.Module,
        patcher,
        patch_config,
    ):
        self.model = model
        self.patcher = patcher
        self.patch_config = patch_config
        self._active = False

    def __enter__(self) -> "PatchedModelSession":
        if self._active:
            raise RuntimeError("PatchedModelSession is already active")

        self.patcher.apply(self.model, self.patch_config)
        self._active = True

        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._active:
            return False

        try:
            self.patcher.remove(self.model)
        finally:
            self._active = False

        return False