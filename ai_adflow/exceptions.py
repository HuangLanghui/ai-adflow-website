class AdFlowError(Exception):
    """Base error for AI-AdFlow."""

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.details = details or {}


class ConfigurationError(AdFlowError):
    """Missing or invalid environment configuration."""


class OpenAIAPIError(AdFlowError):
    """OpenAI API returned an error or unexpected response."""


class AssetError(AdFlowError):
    """Local file or asset processing failed."""


class VideoGenerationError(AdFlowError):
    """Video generation or download failed."""
