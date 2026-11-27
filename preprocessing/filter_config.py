
from dataclasses import dataclass, field


@dataclass
class FilterConfig:
    allowed_countries: set[str] = field(
        default_factory=lambda: {
            "tunisia", "france", "morocco",
            "algeria", "belgium"
        }
    )

    relevant_keywords: set[str] = field(
        default_factory=lambda: {
            "artificial intelligence",
            "machine learning",
            "deep learning",
            "software development",
            "digital platform",
            "web interfaces",
            "backend api",
            "network monitoring",
            "fraud detection",
            "cloud",
            "cybersecurity",
            "automation",
            "angular",
            "spring boot",
            "fastapi",
            "postgresql",
            "docker",
            "python",
            "java",
            "data engineering",
            "data analytics",
            "intelligence artificielle",
            "développement logiciel"
        }
    )

    # Désactivés tant que les données CPV
    # ne sont pas normalisées.
    allowed_cpv_prefixes: set[str] = field(
        default_factory=set
    )

    min_budget: float | None = None
    min_days_before_deadline: int = 3

    reject_expired: bool = True
    require_relevant_keyword: bool = True
    reject_missing_deadline: bool = False
