"""Run an end-to-end classification baseline on generated synthetic examples."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import sys

from sklearn.model_selection import train_test_split

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ai_engine.classification.evaluate import evaluate_classifier  # noqa: E402
from ai_engine.classification.predict import (  # noqa: E402
    load_classifier,
    save_classifier,
)
from ai_engine.classification.preprocessing import TfidfSvmConfig  # noqa: E402
from ai_engine.classification.train import train_classifier  # noqa: E402


LABELS = ("Incident", "Request", "Problem", "Change")
LANGUAGES = ("fr", "en", "ar")
SPLIT_SEED = 2030
SPLIT_CONFIGURATION = {
    "algorithm": "two_stage_stratified_train_test_split",
    "fractions": {"train": 0.5, "validation": 0.25, "test": 0.25},
    "stratification_fields": ["label", "language"],
    "seed": SPLIT_SEED,
    "row_order": "scikit-learn returned order; fingerprint is order-sensitive",
}
MODEL_CONFIG = TfidfSvmConfig(
    max_features=5_000,
    ngram_range=(1, 2),
    min_df=1,
    max_df=1.0,
    sublinear_tf=True,
    class_weight="balanced",
    c=1.0,
    random_state=42,
)


@dataclass(frozen=True)
class SyntheticExample:
    sample_id: str
    text: str
    label: str
    language: str


@dataclass(frozen=True)
class SyntheticSplit:
    examples: tuple[SyntheticExample, ...]

    @property
    def texts(self) -> tuple[str, ...]:
        return tuple(example.text for example in self.examples)

    @property
    def labels(self) -> tuple[str, ...]:
        return tuple(example.label for example in self.examples)


_PHRASES = {
    "Incident": {
        "fr": (
            "Incident panne service indisponible restaurer service",
            "Incident interruption service arrêté rétablir service",
            "Incident coupure service inaccessible remettre service",
            "Incident panne réseau indisponible rétablir service",
        ),
        "en": (
            "Incident outage service unavailable restore service",
            "Incident interruption service stopped restore service",
            "Incident service disruption inaccessible recover service",
            "Incident network outage unavailable restore service",
        ),
        "ar": (
            "حادث انقطاع الخدمة غير متاحة استعادة الخدمة",
            "حادث توقف الخدمة إعادة تشغيل الخدمة",
            "حادث تعطل الخدمة الوصول غير متاح إصلاح الخدمة",
            "حادث انقطاع الشبكة استعادة الخدمة",
        ),
    },
    "Request": {
        "fr": (
            "Demande veuillez accorder accès utilisateur",
            "Request demander création compte accès utilisateur",
            "Demande : cr\u00e9er un acc\u00e8s, \u00e7a r\u00e9soudra le besoin utilisateur",
            "Request solliciter ajout accès compte utilisateur",
        ),
        "en": (
            "Request please grant user access",
            "Request ask to create user account access",
            "Request please provide user permission",
            "Request request additional account access",
        ),
        "ar": (
            "طلب يرجى منح المستخدم صلاحية الوصول",
            "طلب إنشاء حساب مستخدم ومنح الوصول",
            "طلب توفير إذن للمستخدم",
            "طلب إضافة صلاحية إلى حساب المستخدم",
        ),
    },
    "Problem": {
        "fr": (
            "Problème erreur récurrente analyser cause racine",
            "Problem défaut répétitif rechercher cause racine",
            "Problème anomalie persistante diagnostiquer cause racine",
            "Problem incident répété examiner origine erreur",
        ),
        "en": (
            "Problem recurring error investigate root cause",
            "Problem repeated defect analyze root cause",
            "Problem persistent fault diagnose root cause",
            "Problem repeated incident investigate error cause",
        ),
        "ar": (
            "مشكلة خطأ متكرر تحليل السبب الجذري",
            "مشكلة خلل متكرر البحث عن السبب الجذري",
            "مشكلة عطل مستمر تشخيص سبب الخطأ",
            "مشكلة حادث متكرر فحص السبب",
        ),
    },
    "Change": {
        "fr": (
            "Changement planifier déploiement modification planifiée",
            "Change préparer mise à jour modification approuvée",
            "Changement programmer migration fenêtre planifiée",
            "Change déployer nouvelle configuration modification",
        ),
        "en": (
            "Change schedule deployment planned modification",
            "Change prepare software update approved modification",
            "Change plan migration scheduled window",
            "Change deploy new configuration modification",
        ),
        "ar": (
            "تغيير جدولة النشر تعديل مخطط",
            "تغيير إعداد تحديث البرنامج تعديل معتمد",
            "تغيير تخطيط نقل النظام موعد مجدول",
            "تغيير نشر إعداد جديد تعديل النظام",
        ),
    },
}


def build_synthetic_dataset() -> tuple[SyntheticExample, ...]:
    """Create 48 artificial examples; none are sourced from ACSS tickets."""
    examples = []
    index = 0
    for label in LABELS:
        for language in LANGUAGES:
            for phrase in _PHRASES[label][language]:
                sample_id = f"SYNTH-{index:03d}"
                suffix = f"{index:03d}"
                text = (
                    f"{phrase}. Référence {sample_id}; "
                    f"courriel synthpiiuser{suffix}@syntheticmail.test; "
                    f"portail https://synthetichost{suffix}.test/privatepath{suffix}; "
                    "gateway 192.0.2.10."
                )
                examples.append(
                    SyntheticExample(sample_id, text, label, language)
                )
                index += 1
    return tuple(examples)


def create_synthetic_splits(
    examples: tuple[SyntheticExample, ...] | None = None,
) -> dict[str, SyntheticSplit]:
    """Make deterministic, stratified, disjoint 50/25/25 partitions."""
    examples = examples or build_synthetic_dataset()
    strata = [f"{item.label}|{item.language}" for item in examples]
    train, remainder = train_test_split(
        examples,
        test_size=0.5,
        random_state=SPLIT_SEED,
        stratify=strata,
    )
    remainder_strata = [f"{item.label}|{item.language}" for item in remainder]
    validation, test = train_test_split(
        remainder,
        test_size=0.5,
        random_state=SPLIT_SEED,
        stratify=remainder_strata,
    )
    splits = {
        "train": SyntheticSplit(tuple(train)),
        "validation": SyntheticSplit(tuple(validation)),
        "test": SyntheticSplit(tuple(test)),
    }
    for field in ("sample_id", "text"):
        partitions = [
            {getattr(item, field) for item in split.examples}
            for split in splits.values()
        ]
        if any(
            partitions[left] & partitions[right]
            for left, right in ((0, 1), (0, 2), (1, 2))
        ):
            raise ValueError(f"Synthetic split leakage detected for {field}")
    return splits


def run_baseline() -> dict[str, object]:
    """Train, validate, freeze config, test, and round-trip in a temp directory."""
    splits = create_synthetic_splits()
    training = train_classifier(
        splits["train"].texts,
        splits["train"].labels,
        MODEL_CONFIG,
    )
    validation_metrics = evaluate_classifier(
        training.model,
        splits["validation"].texts,
        splits["validation"].labels,
    )

    # Configuration is fixed before this final test split is evaluated.
    predictions_before_save = training.model.predict(splits["test"].texts).tolist()
    test_metrics = evaluate_classifier(
        training.model,
        splits["test"].texts,
        splits["test"].labels,
    )
    vocabulary = set(training.model.named_steps["tfidf"].vocabulary_)
    leaked = {
        token
        for token in vocabulary
        if token.startswith(("synthpiiuser", "synthetichost", "privatepath"))
        or token in {"192", "0", "2", "10"}
    }
    if leaked:
        raise AssertionError("Synthetic sensitive tokens leaked into TF-IDF vocabulary")

    with TemporaryDirectory(prefix="acss-synthetic-baseline-") as directory:
        artifact = save_classifier(
            training.model,
            Path(directory) / "synthetic-classifier.joblib",
        )
        restored = load_classifier(artifact)
        predictions_after_load = restored.predict(splits["test"].texts).tolist()
        if predictions_before_save != predictions_after_load:
            raise AssertionError("Predictions changed after pipeline reload")
        anonymizer_version = restored.named_steps["pii"].version

    return {
        "dataset_kind": "synthetic_only_not_acss_distribution",
        "dataset_size": len(build_synthetic_dataset()),
        "split_sizes": {name: len(split.examples) for name, split in splits.items()},
        "class_distribution": {
            name: dict(sorted(Counter(split.labels).items()))
            for name, split in splits.items()
        },
        "language_distribution": {
            name: dict(sorted(Counter(item.language for item in split.examples).items()))
            for name, split in splits.items()
        },
        "config": MODEL_CONFIG.to_dict(),
        "training_duration_seconds": training.duration_seconds,
        "anonymizer_version": anonymizer_version,
        "vocabulary_sensitive_token_leaks": len(leaked),
        "predictions_preserved_after_reload": True,
        "validation": validation_metrics,
        "test": test_metrics,
    }


def main() -> None:
    print(json.dumps(run_baseline(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
