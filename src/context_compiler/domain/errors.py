"""Typed domain errors for ContextCompiler."""

from __future__ import annotations


class ContextCompilerError(Exception):
    """Base exception for all ContextCompiler domain errors."""


class BillableProviderDisabledError(ContextCompilerError):
    """Raised when a billable external provider is invoked without explicit opt-in."""


class LocalProviderDisabledError(ContextCompilerError):
    """Raised when a local model server provider is invoked without explicit opt-in."""


class EmbeddingCompatibilityError(ContextCompilerError):
    """Raised when an index manifest does not match the active embedding configuration."""


class ProvenanceVerificationError(ContextCompilerError):
    """Raised under strict fallback policy when provenance verification fails."""


class UnknownModelPricingError(ContextCompilerError):
    """Raised when USD estimation is requested for an unconfigured model."""


class IngestionError(ContextCompilerError):
    """Raised when a source document or conversation log cannot be parsed safely."""


class ProviderRequestError(ContextCompilerError):
    """Raised when an external embedding or LLM provider request fails or returns invalid data."""
