"""Versioned development service suggestions; suggestions are never confirmations."""

from __future__ import annotations

from dataclasses import dataclass


SERVICE_TAXONOMY_VERSION = "acss-service-taxonomy-v1"
SERVICE_PROVENANCE = {"HUMAN_CONFIRMED", "TRUSTED_SOURCE", "RULE_SUGGESTED", "UNKNOWN"}
SERVICES = {
    "INTERNAL_IT": frozenset({"VPN", "NETWORK", "AUTHENTICATION", "EMAIL", "SOFTWARE", "HARDWARE", "UNSPECIFIED"}),
    "EXTERNAL_CUSTOMER": frozenset({"BILLING", "PAYMENT", "SUBSCRIPTION", "CUSTOMER_ACCOUNT", "PRODUCT", "CUSTOMER_SERVICE", "UNSPECIFIED"}),
}

# Keyword suggestions are intentionally conservative, multilingual and provisional.
_RULES = {
    "INTERNAL_IT": {
        "VPN": ("vpn", "tunnel", "réseau privé"),
        "NETWORK": ("network", "réseau", "connectivité", "connectivity"),
        "AUTHENTICATION": ("login", "password", "mot de passe", "authentification", "authentication"),
        "EMAIL": ("email", "e-mail", "courriel", "mailbox", "boîte mail"),
        "SOFTWARE": ("application", "software", "logiciel", "crash"),
        "HARDWARE": ("hardware", "matériel", "laptop", "ordinateur", "printer", "imprimante"),
    },
    "EXTERNAL_CUSTOMER": {
        "BILLING": ("billing", "facturation", "invoice", "facture"),
        "PAYMENT": ("payment", "paiement", "card declined", "carte refusée"),
        "SUBSCRIPTION": ("subscription", "abonnement", "renewal", "renouvellement"),
        "CUSTOMER_ACCOUNT": ("account", "compte client", "customer account", "connexion client"),
        "PRODUCT": ("product", "produit", "feature", "fonctionnalité"),
        "CUSTOMER_SERVICE": ("support", "assistance", "service client", "customer service"),
    },
}


@dataclass(frozen=True)
class ServiceAssignment:
    service_id: str | None
    provenance: str
    suggestion: str | None
    taxonomy_version: str = SERVICE_TAXONOMY_VERSION


def suggest_service(lane: str, *, text: str = "", category: str | None = None, team: str | None = None,
                   existing_service: str | None = None, existing_provenance: str = "UNKNOWN") -> ServiceAssignment:
    """Prefer trusted assignments; otherwise return an unconfirmed rule suggestion.

    Text is consumed transiently and is never returned, logged or persisted here.
    Ambiguous or absent evidence produces no service assignment.
    """
    if lane not in SERVICES:
        raise ValueError("unsupported support lane")
    if existing_provenance in {"HUMAN_CONFIRMED", "TRUSTED_SOURCE"}:
        if existing_service not in SERVICES[lane]:
            raise ValueError("trusted service does not belong to the ticket lane")
        return ServiceAssignment(existing_service, existing_provenance, None)

    # Explicit team/category values are accepted only when they exactly map to
    # the development taxonomy; arbitrary values never create new scopes.
    candidates: set[str] = set()
    for source in (team, category):
        if isinstance(source, str):
            normalized = source.strip().casefold()
            for service, terms in _RULES[lane].items():
                if normalized == service.casefold() or normalized in terms:
                    candidates.add(service)
    normalized_text = f" {text.casefold()} "
    for service, terms in _RULES[lane].items():
        if any(term in normalized_text for term in terms):
            candidates.add(service)
    if len(candidates) != 1:
        return ServiceAssignment(None, "UNKNOWN", None)
    suggestion = next(iter(candidates))
    return ServiceAssignment(None, "RULE_SUGGESTED", suggestion)
