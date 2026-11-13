"""G2b vapor case names only. G1.3 liquid/IP case definitions are independent."""

CASE_DEFINITIONS = (
    ("V0_Flat", "flat", None, "flat_rib"),
    ("V1_Blocked", "blocked", 0.0, "grooved"),
    ("V2_Open25", "grooved_f025", 0.25, "grooved"),
    ("V3_Open50", "grooved_f050", 0.50, "grooved"),
    ("V4_Open100", "grooved_f100", 1.0, "grooved"),
)
CANONICAL_CASE_IDS = tuple(row[0] for row in CASE_DEFINITIONS)
LEGACY_TO_CANONICAL = {row[1]: row[0] for row in CASE_DEFINITIONS}
CANONICAL_TO_LEGACY = {row[0]: row[1] for row in CASE_DEFINITIONS}
BASELINE_CASE_ID = "V0_Flat"
PRIMARY_CASE_ID = "V3_Open50"
CASES = tuple((canonical, fraction) for canonical, _, fraction, _ in CASE_DEFINITIONS)


def canonical_case_id(identifier):
    """Accept actual old G2b IDs and canonical IDs; never alias G1.3 names."""
    if identifier in CANONICAL_TO_LEGACY:
        return identifier
    if identifier in LEGACY_TO_CANONICAL:
        return LEGACY_TO_CANONICAL[identifier]
    raise ValueError(f"Unknown G2b vapor case identifier: {identifier!r}")


def legacy_case_id(identifier):
    return CANONICAL_TO_LEGACY[canonical_case_id(identifier)]


def canonical_results(results):
    """Read-only shallow view accepting either historical or canonical keys."""
    normalized = {}
    for key, value in results.items():
        canonical = canonical_case_id(key)
        if canonical in normalized:
            raise ValueError(f"Duplicate G2b case/alias: {canonical}")
        normalized[canonical] = value
    if set(normalized) != set(CANONICAL_CASE_IDS):
        raise ValueError("G2b comparison requires all five saved vapor cases")
    return {key: normalized[key] for key in CANONICAL_CASE_IDS}
