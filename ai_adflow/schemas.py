from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ProductProfile:
    product_name: str
    brand_name: str | None
    colors: list[str]
    materials: list[str]
    shape_description: str
    key_components: list[str]
    style_keywords: list[str]
    negative_constraints: list[str]
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProductProfile:
        return cls(
            product_name=str(data.get("product_name", "")),
            brand_name=data.get("brand_name"),
            colors=list(data.get("colors") or []),
            materials=list(data.get("materials") or []),
            shape_description=str(data.get("shape_description", "")),
            key_components=list(data.get("key_components") or []),
            style_keywords=list(data.get("style_keywords") or []),
            negative_constraints=list(data.get("negative_constraints") or []),
            summary=str(data.get("summary", "")),
        )


@dataclass
class CopyBlock:
    tagline: str
    body: str
    cta: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class CopyPack:
    professional: CopyBlock
    emotional: CopyBlock
    promotional: CopyBlock

    def to_dict(self) -> dict[str, dict[str, str]]:
        return {
            "professional": self.professional.to_dict(),
            "emotional": self.emotional.to_dict(),
            "promotional": self.promotional.to_dict(),
        }


@dataclass
class ImagePrompts:
    poster_a: str
    poster_b: str
    lifestyle: str
    banner: str
    video: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class GenerationPlan:
    copies: CopyPack
    image_prompts: ImagePrompts
    voiceover_script: str
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "copies": self.copies.to_dict(),
            "image_prompts": self.image_prompts.to_dict(),
            "voiceover_script": self.voiceover_script,
            **({"raw": self.raw} if self.raw else {}),
        }


@dataclass
class QualityReport:
    passed: bool
    checks: list[dict[str, Any]]
    retry_suggestion: str | None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": self.checks,
            "retry_suggestion": self.retry_suggestion,
            **({"raw": self.raw} if self.raw else {}),
        }
