class NNError(Exception):
    pass


class UnsupportedCapabilityError(NNError):
    pass


class ModelLoadError(NNError):
    pass


class GenerationError(NNError):
    pass


class TrainingError(NNError):
    pass


class PatchError(NNError):
    pass


class IncompatiblePatchError(PatchError):
    pass