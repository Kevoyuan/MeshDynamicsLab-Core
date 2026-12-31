"""MeshDynamics Lab: independent educational GNN surrogate for 3D elastic mesh dynamics."""

from .schema import SCHEMA_VERSION, SI_UNITS, CaseData, SchemaValidationError

__all__ = [
    "SCHEMA_VERSION",
    "SI_UNITS",
    "CaseData",
    "SchemaValidationError",
]
__version__ = "0.8.0.dev0"
