"""CampusPe resume <-> job-description suitability matcher.

Public entry point:  from matcher import predict
"""


def predict(resume: str, job_description: str) -> dict:
    """Lazy wrapper so importing helper modules does not load the model."""
    from .inference import predict as _predict
    return _predict(resume, job_description)
