"""Composable, fail-explicit auto-triage capabilities for support agents."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import math
import os
import re
import time
import json
from typing import Protocol

from ai_engine.classification.pii.anonymizer import PIIAnonymizer
from backend.app.schemas.tickets import (
    CapabilityStatus,
    CategoryRecommendation,
    PriorityRecommendation,
    RoutingRecommendation,
    SentimentRecommendation,
    SupportLane,
    TriageResponse,
)
from backend.app.services.classification_service import ClassificationService


@dataclass(frozen=True)
class TicketInput:
    lane: SupportLane
    subject: str
    description: str
    affected_users: int | None = None
    language_code: str | None = None


class SentimentProvider(Protocol):
    name: str
    version: str
    supported_languages: tuple[str, ...]

    def analyze(self, text: str, language: str | None = None) -> tuple[str, float | None]: ...


class UnavailableSentimentProvider:
    """Default until a locally available and language-validated model exists."""

    name = "unavailable"
    version = "none"
    supported_languages: tuple[str, ...] = ()

    def analyze(self, text: str, language: str | None = None) -> tuple[str, float | None]:
        del text, language
        raise RuntimeError("No validated local sentiment model is configured")


class VaderSentimentProvider:
    """English lexicon/rule sentiment; the compound score is not a probability."""

    name = "vaderSentiment"
    version: str
    supported_languages = ("en",)
    decision_policy = "compound>=0.05:positive;<=-0.05:negative;otherwise:neutral"

    def __init__(self, analyzer=None) -> None:
        try:
            from importlib.metadata import version
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        except ImportError:
            raise RuntimeError("vaderSentiment dependency is unavailable") from None
        self.version = f"{version('vaderSentiment')}:{self.decision_policy}"
        self._analyzer = analyzer or SentimentIntensityAnalyzer()

    def analyze(self, text: str, language: str | None = None) -> tuple[str, float | None]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("sentiment text must be non-empty")
        normalized = language.split("-", 1)[0].casefold() if language else None
        if normalized not in self.supported_languages:
            raise ValueError("sentiment language is unsupported")
        try:
            compound = float(self._analyzer.polarity_scores(text)["compound"])
        except Exception:
            raise RuntimeError("sentiment analysis failed") from None
        if not math.isfinite(compound) or not -1.0 <= compound <= 1.0:
            raise ValueError("sentiment score is invalid")
        if compound >= 0.05:
            return "POSITIVE", None
        if compound <= -0.05:
            return "NEGATIVE", None
        return "NEUTRAL", None


def build_sentiment_provider() -> SentimentProvider:
    """Select a local English provider when installed, otherwise fail explicitly."""
    try:
        return VaderSentimentProvider()
    except RuntimeError:
        return UnavailableSentimentProvider()


def _configured_languages(variable: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(variable)
    selected = (
        tuple(value.strip().casefold() for value in raw.split(",") if value.strip())
        if raw is not None
        else default
    )
    if not selected or any(value not in {"en", "fr"} for value in selected):
        return ()
    return tuple(dict.fromkeys(selected))


class PriorityPolicy:
    name = "acss_explicit_impact_rules"
    version = "0.2.0-dev"
    _security = re.compile(r"\b(data breach|security incident|ransomware|account compromised|credential leak|fuite de données|incident de sécurité|rançongiciel|compte compromis|identifiants divulgués)\b", re.I)
    _outage = re.compile(r"\b(outage|service down|cannot access|cannot connect|can't connect|unable to connect|unavailable|not working|panne|service indisponible|ne peuvent plus accéder|impossible de se connecter|ne fonctionne plus|hors service)\b", re.I)
    _urgent = re.compile(r"\b(deadline|time[- ]critical|business[- ]critical|production stopped|urgent|délai critique|production arrêtée)\b", re.I)

    def __init__(self, supported_languages: tuple[str, ...] | None = None) -> None:
        self.supported_languages = supported_languages or _configured_languages(
            "ACSS_TRIAGE_PRIORITY_LANGUAGES", ("en", "fr")
        )

    @property
    def fingerprint(self) -> str:
        return sha256("|".join((self.name, self.version, ",".join(self.supported_languages), self._security.pattern, self._outage.pattern, self._urgent.pattern)).encode()).hexdigest()

    def recommend(self, ticket: TicketInput) -> PriorityRecommendation:
        language = ticket.language_code.split("-", 1)[0].casefold() if ticket.language_code else None
        if language not in self.supported_languages:
            return PriorityRecommendation(
                status=CapabilityStatus.UNSUPPORTED,
                value=None,
                policy_name=self.name,
                policy_version=self.version,
                policy_fingerprint=self.fingerprint,
                evidence=[],
                reason="The current keyword policy supports English only; assess priority manually.",
            )
        text = _anonymized_text(ticket)
        evidence: list[str] = []
        if self._security.search(text):
            value = "CRITICAL"
            evidence.append("explicit_security_indicator")
        elif ticket.affected_users is not None and ticket.affected_users >= 100:
            value = "CRITICAL"
            evidence.append("affected_users_at_least_100")
        elif self._outage.search(text):
            value = "HIGH"
            evidence.append("explicit_service_disruption")
        elif ticket.affected_users is not None and ticket.affected_users >= 10:
            value = "HIGH"
            evidence.append("affected_users_at_least_10")
        elif self._urgent.search(text):
            value = "HIGH"
            evidence.append("explicit_time_sensitive_impact")
        elif ticket.affected_users == 1:
            value = "LOW"
            evidence.append("single_affected_user")
        else:
            value = "MEDIUM"
            evidence.append("default_pending_agent_review")
        return PriorityRecommendation(
            status=CapabilityStatus.UNCERTAIN,
            value=value,
            policy_name=self.name,
            policy_version=self.version,
            policy_fingerprint=self.fingerprint,
            evidence=evidence,
            reason="Development policy only; no business-approved priority thresholds are configured.",
        )


class InternalCategoryPolicy:
    """Transparent English/French taxonomy hints; never an ML prediction."""

    name = "acss_internal_taxonomy_rules"
    version = "0.1.0-dev"
    _rules = (
        ("en", "Incident", re.compile(r"\b(outage|service down|unavailable|cannot connect|can't connect|unable to connect|cannot access|not working|network down)\b", re.I), "explicit_service_disruption"),
        ("fr", "Incident", re.compile(r"\b(panne|service indisponible|impossible de se connecter|ne peu(?:t|vent) plus acc[eéè]der|ne fonctionne plus|r[eé]seau indisponible)\b", re.I), "explicit_service_disruption"),
        ("en", "Request", re.compile(r"\b(request|please grant|need access|how do i|how to|would like to)\b", re.I), "explicit_service_request"),
        ("fr", "Request", re.compile(r"\b(demande|merci de m'accorder|besoin d'acc[eéè]s|comment faire|voudrais)\b", re.I), "explicit_service_request"),
        ("en", "Problem", re.compile(r"\b(recurring|keeps failing|repeatedly|persistent issue|software bug|same issue again)\b", re.I), "explicit_recurring_problem"),
        ("fr", "Problem", re.compile(r"\b(r[eé]current|[eé]choue [eè] chaque fois|probl[eè]me persistant|bogue|m[eê]me probl[eè]me)\b", re.I), "explicit_recurring_problem"),
        ("en", "Change", re.compile(r"\b(planned change|scheduled deployment|configuration change|planned migration|scheduled update)\b", re.I), "explicit_planned_change"),
        ("fr", "Change", re.compile(r"\b(changement planifi[eé]|d[eé]ploiement planifi[eé]|modification de configuration|migration planifi[eé]e|mise [aà] jour planifi[eé]e)\b", re.I), "explicit_planned_change"),
    )

    def __init__(self, supported_languages: tuple[str, ...] | None = None) -> None:
        self.supported_languages = supported_languages or _configured_languages(
            "ACSS_TRIAGE_CATEGORY_RULE_LANGUAGES", ("en", "fr")
        )

    @property
    def fingerprint(self) -> str:
        rules = "|".join(f"{language}:{label}:{pattern.pattern}:{evidence}" for language, label, pattern, evidence in self._rules)
        return sha256(f"{self.name}|{self.version}|{','.join(self.supported_languages)}|{rules}".encode()).hexdigest()

    def recommend(self, ticket: TicketInput) -> CategoryRecommendation:
        language = ticket.language_code.split("-", 1)[0].casefold() if ticket.language_code else None
        if ticket.lane != SupportLane.INTERNAL_IT or language not in self.supported_languages:
            return CategoryRecommendation(
                status=CapabilityStatus.UNSUPPORTED,
                provider=self.name,
                provider_version=self.version,
                release_status="development_rule_based",
                reason="The internal taxonomy policy supports only configured English/French internal tickets; assess manually.",
            )
        text = _anonymized_text(ticket)
        matches = {
            (label, evidence)
            for rule_language, label, pattern, evidence in self._rules
            if rule_language == language and pattern.search(text)
        }
        labels = {label for label, _ in matches}
        if len(labels) != 1:
            return CategoryRecommendation(
                status=CapabilityStatus.UNSUPPORTED if not labels else CapabilityStatus.UNCERTAIN,
                provider=self.name,
                provider_version=self.version,
                release_status="development_rule_based",
                reason="No unique internal taxonomy rule matched; an agent must assign the category.",
            )
        label = next(iter(labels))
        evidence = sorted(item for matched_label, item in matches if matched_label == label)
        return CategoryRecommendation(
            status=CapabilityStatus.UNCERTAIN,
            value=label,
            provider=self.name,
            provider_version=self.version,
            release_status="development_rule_based",
            reason=f"Development taxonomy suggestion ({', '.join(evidence)}); mandatory agent confirmation.",
        )


class RoutingPolicy:
    name = "acss_dual_lane_keyword_routing"
    version = "0.3.0-dev"

    _rules = (
        (SupportLane.INTERNAL_IT, re.compile(r"\b(vpn|network|wi-?fi|connectivity|dns|réseau|connexion|sans[- ]fil)\b", re.I), "IT_NETWORK"),
        (SupportLane.INTERNAL_IT, re.compile(r"\b(password|login|account|access|permission|mfa|mot de passe|identifiant|accès|compte|autorisation)\b", re.I), "IT_IDENTITY_ACCESS"),
        (SupportLane.INTERNAL_IT, re.compile(r"\b(laptop|keyboard|monitor|hardware|device|ordinateur|clavier|écran|matériel|appareil)\b", re.I), "IT_HARDWARE"),
        (SupportLane.EXTERNAL_CUSTOMER, re.compile(r"\b(payment|billing|charged|invoice|subscription|refund|paiement|facturation|facturé|facture|abonnement|remboursement)\b", re.I), "CUSTOMER_BILLING"),
        (SupportLane.EXTERNAL_CUSTOMER, re.compile(r"\b(product|feature|app|software|technical|error|produit|fonctionnalité|application|logiciel|technique|erreur)\b", re.I), "CUSTOMER_TECHNICAL_SUPPORT"),
    )

    _available_teams = {
        SupportLane.INTERNAL_IT: frozenset({"IT_NETWORK", "IT_IDENTITY_ACCESS", "IT_HARDWARE", "IT_SOFTWARE", "IT_SERVICE_DESK"}),
        SupportLane.EXTERNAL_CUSTOMER: frozenset({"CUSTOMER_BILLING", "CUSTOMER_TECHNICAL_SUPPORT", "CUSTOMER_PRODUCT_SUPPORT", "CUSTOMER_SERVICE", "CUSTOMER_COMPLAINTS"}),
    }

    def __init__(
        self,
        supported_languages: tuple[str, ...] | None = None,
        category_team_map: dict[tuple[SupportLane, str], str] | None = None,
    ) -> None:
        self.supported_languages = supported_languages or _configured_languages(
            "ACSS_TRIAGE_ROUTING_LANGUAGES", ("en", "fr")
        )
        configured = category_team_map
        if configured is None:
            raw = os.environ.get("ACSS_ROUTING_CATEGORY_TEAM_MAP", "").strip()
            try:
                values = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                raise ValueError("ACSS_ROUTING_CATEGORY_TEAM_MAP must be valid JSON") from None
            if not isinstance(values, dict):
                raise ValueError("ACSS_ROUTING_CATEGORY_TEAM_MAP must be a JSON object")
            configured = {}
            for key, team in values.items():
                if not isinstance(key, str) or ":" not in key or not isinstance(team, str):
                    raise ValueError("routing category mappings must be lane:category to team")
                lane_value, category = key.split(":", 1)
                try:
                    lane = SupportLane(lane_value)
                except ValueError:
                    raise ValueError("routing category mapping contains an unsupported lane") from None
                if category not in {"Incident", "Request", "Problem", "Change"} or team not in self._available_teams[lane]:
                    raise ValueError("routing category mapping is outside the configured taxonomy")
                configured[(lane, category)] = team
        for (lane, category), team in configured.items():
            if lane not in self._available_teams or category not in {"Incident", "Request", "Problem", "Change"} or team not in self._available_teams[lane]:
                raise ValueError("routing category mapping is outside the configured taxonomy")
        self.category_team_map = dict(configured)

    @property
    def fingerprint(self) -> str:
        rules = "|".join(f"{lane.value}:{pattern.pattern}:{team}" for lane, pattern, team in self._rules)
        mappings = "|".join(f"{lane.value}:{category}:{team}" for (lane, category), team in sorted(self.category_team_map.items(), key=lambda item: (item[0][0].value, item[0][1])))
        return sha256(f"{self.name}|{self.version}|{','.join(self.supported_languages)}|{rules}|{mappings}".encode()).hexdigest()

    def recommend(
        self,
        ticket: TicketInput,
        category: CategoryRecommendation | None = None,
    ) -> RoutingRecommendation:
        language = ticket.language_code.split("-", 1)[0].casefold() if ticket.language_code else None
        if language not in self.supported_languages:
            return RoutingRecommendation(
                status=CapabilityStatus.UNSUPPORTED,
                team=None,
                policy_name=self.name,
                policy_version=self.version,
                policy_fingerprint=self.fingerprint,
                reason="The current keyword routing policy supports English only; assign manually.",
                manual_review=True,
            )
        text = _anonymized_text(ticket)
        model_team = None
        if category is not None and category.status in {CapabilityStatus.SUCCESS, CapabilityStatus.UNCERTAIN} and category.value:
            model_team = self.category_team_map.get((ticket.lane, category.value))
        for lane, pattern, team in self._rules:
            if lane == ticket.lane and pattern.search(text):
                if model_team is not None and model_team != team:
                    return RoutingRecommendation(
                        status=CapabilityStatus.UNCERTAIN,
                        team=None,
                        policy_name=self.name,
                        policy_version=self.version,
                        policy_fingerprint=self.fingerprint,
                        reason="Category mapping and lane keyword evidence conflict; assign manually.",
                        manual_review=True,
                    )
                selected_team = model_team or team
                return RoutingRecommendation(
                    status=CapabilityStatus.UNCERTAIN,
                    team=selected_team,
                    policy_name=self.name,
                    policy_version=self.version,
                    policy_fingerprint=self.fingerprint,
                    reason=(
                        "Category-aware development suggestion; team mapping requires agent confirmation."
                        if model_team
                        else "Lane keyword development suggestion; team mapping requires agent confirmation."
                    ),
                    manual_review=True,
                )
        if model_team is not None:
            return RoutingRecommendation(
                status=CapabilityStatus.UNCERTAIN,
                team=model_team,
                policy_name=self.name,
                policy_version=self.version,
                policy_fingerprint=self.fingerprint,
                reason="Explicit lane/category mapping; confidence thresholds are not approved, so confirm manually.",
                manual_review=True,
            )
        return RoutingRecommendation(
            status=CapabilityStatus.UNSUPPORTED,
            team=None,
            policy_name=self.name,
            policy_version=self.version,
            policy_fingerprint=self.fingerprint,
            reason="No lane-specific route matched; assign manually.",
            manual_review=True,
        )


class TriageOrchestrator:
    """Coordinates independent capabilities and keeps partial results useful."""

    def __init__(
        self,
        *,
        classifier: ClassificationService | None,
        category_supported_lanes: tuple[SupportLane, ...] = (),
        category_supported_languages: tuple[str, ...] = (),
        priority_policy: PriorityPolicy | None = None,
        routing_policy: RoutingPolicy | None = None,
        internal_category_policy: InternalCategoryPolicy | None = None,
        sentiment_provider: SentimentProvider | None = None,
    ) -> None:
        self.classifier = classifier
        self.category_supported_lanes = frozenset(category_supported_lanes)
        self.category_supported_languages = frozenset(value.casefold() for value in category_supported_languages)
        self.priority_policy = priority_policy or PriorityPolicy()
        self.routing_policy = routing_policy or RoutingPolicy()
        self.internal_category_policy = internal_category_policy or InternalCategoryPolicy()
        self.sentiment_provider = sentiment_provider or build_sentiment_provider()

    def run(self, ticket: TicketInput, *, ticket_id: str) -> TriageResponse:
        started = time.perf_counter()
        category = self._category(ticket)
        priority = self.priority_policy.recommend(ticket)
        routing = self.routing_policy.recommend(ticket, category)
        sentiment = self._sentiment(ticket)
        manual = any(
            item.status != CapabilityStatus.SUCCESS
            for item in (category, priority, routing, sentiment)
        ) or routing.manual_review
        return TriageResponse(
            id="pending",
            ticket_id=ticket_id,
            created_at=datetime.now(timezone.utc),
            duration_ms=max((time.perf_counter() - started) * 1000.0, 0.0),
            requires_manual_review=manual,
            category=category,
            priority=priority,
            routing=routing,
            sentiment=sentiment,
        )

    def _category(self, ticket: TicketInput) -> CategoryRecommendation:
        if ticket.lane == SupportLane.INTERNAL_IT and ticket.lane not in self.category_supported_lanes:
            return self.internal_category_policy.recommend(ticket)
        if ticket.lane not in self.category_supported_lanes:
            return CategoryRecommendation(status=CapabilityStatus.UNSUPPORTED, reason="Category model has no verified applicability for this support lane.")
        normalized_language = ticket.language_code.split("-", 1)[0].casefold() if ticket.language_code else None
        if normalized_language not in self.category_supported_languages:
            return CategoryRecommendation(status=CapabilityStatus.UNSUPPORTED, reason="Category model has no declared support for this ticket language.")
        if self.classifier is None:
            return CategoryRecommendation(status=CapabilityStatus.UNAVAILABLE, reason="Classifier is unavailable; manual category review is required.")
        metadata = self.classifier.metadata
        if metadata.development_only or metadata.dataset_provenance.casefold() == "synthetic":
            return CategoryRecommendation(status=CapabilityStatus.UNAVAILABLE, reason="Development/synthetic classifier cannot provide a ticket category recommendation.")
        try:
            result = self.classifier.classify(f"{ticket.subject}\n{ticket.description}")
        except Exception:
            return CategoryRecommendation(status=CapabilityStatus.FAILED, model_name=metadata.model_name, model_version=metadata.model_version, reason="Category inference failed; manual review is required.")
        return CategoryRecommendation(
            status=CapabilityStatus.SUCCESS,
            value=result.label,
            confidence=result.confidence,
            provider="trained_model",
            provider_version=metadata.model_version,
            model_name=result.model_name,
            model_version=result.model_version,
            source_run_id=metadata.source_run_id,
            dataset_provenance=metadata.dataset_provenance,
            dataset_version=metadata.dataset_version,
            anonymizer_version=metadata.anonymizer_version,
            confidence_method=metadata.confidence_method,
            confidence_calibrated=metadata.confidence_calibrated,
            release_status=metadata.release_status,
            reason="Model recommendation; requires agent review before approval.",
        )

    def _sentiment(self, ticket: TicketInput) -> SentimentRecommendation:
        declared_languages = list(self.sentiment_provider.supported_languages)
        normalized_language = ticket.language_code.split("-", 1)[0].casefold() if ticket.language_code else None
        provider_languages = {language.casefold() for language in self.sentiment_provider.supported_languages}
        if normalized_language not in provider_languages:
            return SentimentRecommendation(status=CapabilityStatus.UNAVAILABLE, value="UNKNOWN", provider=self.sentiment_provider.name, provider_version=self.sentiment_provider.version, supported_languages=declared_languages, reason="No validated sentiment provider is configured for the declared ticket language.")
        try:
            value, confidence = self.sentiment_provider.analyze(_anonymized_text(ticket), normalized_language)
            if value not in {"POSITIVE", "NEUTRAL", "NEGATIVE", "UNKNOWN"}:
                raise ValueError("unsupported sentiment result")
            if confidence is not None and (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence)
                or not 0.0 <= confidence <= 1.0
            ):
                raise ValueError("invalid sentiment confidence")
            return SentimentRecommendation(status=CapabilityStatus.SUCCESS, value=value, confidence=confidence, provider=self.sentiment_provider.name, provider_version=self.sentiment_provider.version, supported_languages=declared_languages, reason="Local provider result; sentiment score is not a calibrated probability and agent review remains required.")
        except Exception:
            return SentimentRecommendation(status=CapabilityStatus.UNAVAILABLE, value="UNKNOWN", provider=self.sentiment_provider.name, provider_version=self.sentiment_provider.version, supported_languages=declared_languages, reason="Local sentiment provider failed; manual sentiment review is required.")


_PII_ANONYMIZER = PIIAnonymizer()


def _anonymized_text(ticket: TicketInput) -> str:
    """Run stateless redaction before any rule or provider sees ticket text."""
    return _PII_ANONYMIZER.anonymize_text(f"{ticket.subject}\n{ticket.description}")
