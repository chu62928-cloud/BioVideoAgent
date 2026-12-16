"""BioVideoAgent core. Load the original agent only on explicit request."""


def __getattr__(name):
    if name == "BiologyExpertAgent":
        from .legacy.agent import BiologyExpertAgent
        return BiologyExpertAgent
    raise AttributeError(name)
