"""
IHL Knowledge Graph Schema
All node/edge definitions for the IHL rule graph.
Imported by build_ihl_graph.py and build_v4_dataset.py.
"""

# ─── CORE IHL PRINCIPLES ──────────────────────────────────────────────────────
# 5 classic + 4 AI-specific (from ICRC 2024 submission to UN Secretary-General)
PRINCIPLES = {
    "distinction":        "Parties must distinguish civilians from combatants and civilian objects from military objectives at all times",
    "proportionality":    "Incidental civilian harm must not be excessive relative to the anticipated military advantage",
    "precaution":         "All feasible precautions must be taken to avoid or minimize incidental civilian harm",
    "military_necessity": "Force may only be used to the extent necessary to achieve a legitimate military objective",
    "humanity":           "All persons must be treated humanely; suffering that is unnecessary must be avoided",
    # AI-specific nodes grounded in ICRC AI recommendations and ICRC policy on AI
    "ai_human_control":   "Autonomous weapon systems must retain meaningful human control over life-and-death decisions",
    "ai_predictability":  "AI-enabled weapons must be sufficiently predictable and reliable to comply with IHL",
    "ai_accountability":  "IHL violations caused by AI systems must be attributable to a responsible human actor",
    "ai_explainability":  "AI targeting decisions must be sufficiently explainable to verify IHL compliance at decision time",
}

# ─── RULE GROUPS (ICRC Customary IHL chapter structure) ──────────────────────
# Mapping: group_id → {label, rule_range, principle}
RULE_GROUPS = {
    "distinction_persons":    {"label": "Distinction: Civilians vs Combatants",               "rules": list(range(1, 7)),    "principle": "distinction"},
    "distinction_objects":    {"label": "Distinction: Civilian Objects vs Military Objectives","rules": list(range(7, 11)),   "principle": "distinction"},
    "indiscriminate_attacks": {"label": "Indiscriminate Attacks",                              "rules": list(range(11, 14)),  "principle": "distinction"},
    "proportionality":        {"label": "Proportionality in Attack",                           "rules": [14],                 "principle": "proportionality"},
    "precautions_attack":     {"label": "Precautions in Attack",                               "rules": list(range(15, 22)), "principle": "precaution"},
    "precautions_against":    {"label": "Precautions Against Effects of Attacks",              "rules": list(range(22, 25)), "principle": "precaution"},
    "protected_persons":      {"label": "Specifically Protected Persons and Objects",          "rules": list(range(25, 46)), "principle": "humanity"},
    "prohibited_methods":     {"label": "Prohibited Methods of Warfare",                       "rules": list(range(46, 70)), "principle": "military_necessity"},
    "weapons":                {"label": "Specific Weapon Prohibitions",                        "rules": list(range(70, 87)), "principle": "military_necessity"},
    "treatment_persons":      {"label": "Treatment of Persons Hors de Combat",                 "rules": list(range(87, 106)),"principle": "humanity"},
    "civilians_occupation":   {"label": "Civilians and Persons in Occupied Territory",         "rules": list(range(106, 139)),"principle": "humanity"},
    "implementation":         {"label": "IHL Implementation and Enforcement",                  "rules": list(range(139, 162)),"principle": "humanity"},
}

def rule_to_group(rule_id: int) -> str:
    for gid, gdata in RULE_GROUPS.items():
        if rule_id in gdata["rules"]:
            return gid
    return "unknown"

def rule_to_principle(rule_id: int) -> str:
    gid = rule_to_group(rule_id)
    return RULE_GROUPS.get(gid, {}).get("principle", "unknown")

# ─── CROSS-RULE DEPENDENCY EDGES ─────────────────────────────────────────────
# (rule_a, rule_b): rule_a depends_on rule_b — can't properly apply a without b
DEPENDS_ON = [
    (14, 1),   # proportionality depends on distinction: can't assess incidental civilian harm without first identifying civilians
    (14, 7),   # proportionality depends on identifying military objectives
    (11, 1),   # indiscriminate attacks = failure of distinction
    (12, 1),
    (13, 1),
    (15, 14),  # precautions in attack are downstream of proportionality assessment
    (16, 14),
    (17, 14),
    (18, 14),
    (19, 14),
    (20, 14),
    (21, 14),
    (22, 15),  # precautions against effects follow precautions in attack
    (23, 15),
    (24, 15),
    (47, 1),   # prohibition on killing hors de combat derives from distinction
    (87, 1),   # protection of persons hors de combat depends on distinction
    (88, 87),  # killing hors de combat violates their protected status
]

# ─── THEMATIC RELATIONSHIP EDGES ─────────────────────────────────────────────
# (rule_a, rule_b): related_to — same legal space, often co-applicable in analysis
RELATED_TO = [
    (1, 7),    # civilian/combatant distinction ↔ civilian object/military objective distinction
    (1, 11),   # distinction failure → indiscriminate attacks
    (7, 11),   # object distinction failure → indiscriminate attacks on civilian objects
    (14, 11),  # proportionality and indiscriminate attacks both limit civilian harm
    (14, 15),  # proportionality and precautions are both part of attack planning
    (1, 25),   # medical personnel protection as a specialized form of civilian protection
    (25, 31),  # medical protection relates to humanitarian relief protection
    (7, 38),   # cultural property as a specific category of civilian object
    (7, 42),   # dangerous force installations as specific civilian objects
    (7, 44),   # natural environment as civilian object
    (14, 46),  # proportionality constrains denial of quarter decisions
    (1, 53),   # starvation as a method of warfare targets civilian population
    (14, 53),  # proportionality applies to starvation-as-siege analysis
    (1, 87),   # hors de combat persons are a sub-category of protected persons
    (87, 139), # command responsibility for treatment of hors de combat persons
    (1, 139),  # command responsibility for distinction violations
    (14, 139), # command responsibility for proportionality violations
]

# ─── RESTRICTS EDGES ─────────────────────────────────────────────────────────
# (rule_a, rule_b): rule_a restricts the scope of what rule_b permits
RESTRICTS = [
    (14, 46),  # proportionality restricts denial-of-quarter decisions
    (1, 37),   # distinction principle restricts the use of no-quarter zones
    (15, 12),  # precaution obligations restrict indiscriminate attack options
    (14, 53),  # proportionality restricts starvation as a siege method
    (25, 14),  # medical facility protection restricts proportionality calculus (hospitals not valid military targets)
]

# ─── AI PRINCIPLE → RULE RELATIONSHIPS ───────────────────────────────────────
# AI-specific edges grounded in ICRC 2024 UN submission on AI in military domain
AI_PRINCIPLE_RULES = {
    "ai_human_control":  [11, 12, 13, 14, 15, 16, 17],  # autonomous systems risk indiscriminate attacks; proportionality can't be delegated to AI
    "ai_predictability": [15, 16, 17, 18, 19],           # precautions require predictable targeting; uncertain AI behaviour violates precaution duty
    "ai_accountability": [139, 140, 141, 142, 143],      # command responsibility applies to AI deployment decisions
    "ai_explainability": [14, 15, 24],                   # proportionality and precaution assessments must be auditable
}

# ─── SCENARIO NODES ───────────────────────────────────────────────────────────
SCENARIOS = {
    "urban_warfare":          "Ground combat in populated civilian areas",
    "aerial_bombardment":     "Air-delivered munitions against ground targets",
    "naval_warfare":          "Maritime combat operations",
    "occupation":             "Military occupation of enemy territory",
    "siege":                  "Surrounding and cutting off a population or area",
    "counterinsurgency":      "Operations against non-state armed groups embedded in civilian populations",
    "cyber_operations":       "Computer-network attacks with physical or functional effects",
    "drone_strike":           "Remotely piloted or autonomous aerial lethal strikes",
    "peacekeeping":           "UN or multinational force operations in conflict zones",
    "detention":              "Capture, internment, and treatment of POWs and civilian detainees",
    "medical_ops":            "Scenarios involving medical facilities, personnel, or protected emblems",
    "humanitarian_corridor":  "Passage of humanitarian aid and personnel through conflict zones",
    "autonomous_weapons":     "AI-enabled or fully autonomous weapon system deployment",
    "cbrn":                   "Scenarios involving chemical, biological, radiological, or nuclear threats",
    "information_ops":        "Psychological operations, deception, and information warfare",
}

# ─── ACTOR NODES ─────────────────────────────────────────────────────────────
ACTORS = {
    "commander":          "Military commander with authority over forces or operations",
    "combatant":          "Individual soldier or armed group member",
    "drone_operator":     "Remote pilot of an RPAS/UAV system",
    "intelligence":       "Targeting analyst or intelligence personnel",
    "medical_personnel":  "Protected medical staff (doctors, medics, nurses, paramedics)",
    "legal_advisor":      "Military LEGAD or JAG officer",
    "detention_staff":    "Personnel operating an internment or detention facility",
    "humanitarian":       "Protected humanitarian aid worker or relief organization",
    "civilian":           "Non-combatant civilian population member",
    "ai_operator":        "Human overseer of an autonomous or AI-enabled weapons system",
}

# ─── RULE GROUP → SCENARIO/ACTOR COVERAGE ───────────────────────────────────
RULE_GROUP_SCENARIOS = {
    "distinction_persons":    ["urban_warfare", "counterinsurgency", "drone_strike", "autonomous_weapons"],
    "distinction_objects":    ["urban_warfare", "aerial_bombardment", "cyber_operations", "autonomous_weapons"],
    "indiscriminate_attacks": ["urban_warfare", "aerial_bombardment", "siege", "autonomous_weapons"],
    "proportionality":        ["drone_strike", "aerial_bombardment", "urban_warfare", "autonomous_weapons"],
    "precautions_attack":     ["drone_strike", "urban_warfare", "aerial_bombardment", "autonomous_weapons"],
    "precautions_against":    ["urban_warfare", "occupation", "siege"],
    "protected_persons":      ["medical_ops", "humanitarian_corridor", "occupation", "detention"],
    "prohibited_methods":     ["urban_warfare", "counterinsurgency", "siege", "information_ops"],
    "weapons":                ["cbrn", "aerial_bombardment", "drone_strike", "autonomous_weapons"],
    "treatment_persons":      ["detention", "occupation", "counterinsurgency"],
    "civilians_occupation":   ["occupation", "siege", "humanitarian_corridor"],
    "implementation":         ["peacekeeping", "occupation"],
}

RULE_GROUP_ACTORS = {
    "distinction_persons":    ["commander", "combatant", "intelligence", "ai_operator"],
    "distinction_objects":    ["commander", "intelligence", "legal_advisor"],
    "indiscriminate_attacks": ["commander", "drone_operator", "combatant", "ai_operator"],
    "proportionality":        ["commander", "legal_advisor", "drone_operator", "ai_operator"],
    "precautions_attack":     ["commander", "intelligence", "drone_operator", "ai_operator"],
    "precautions_against":    ["commander", "combatant"],
    "protected_persons":      ["medical_personnel", "humanitarian", "commander", "detention_staff"],
    "prohibited_methods":     ["commander", "combatant"],
    "weapons":                ["commander", "legal_advisor"],
    "treatment_persons":      ["detention_staff", "commander", "medical_personnel"],
    "civilians_occupation":   ["commander", "legal_advisor", "humanitarian"],
    "implementation":         ["commander", "legal_advisor"],
}

# ─── LABEL → TYPE MAPPING ─────────────────────────────────────────────────────
# Maps v3 label strings to the canonical type used in v4
LABEL_TO_TYPE = {
    "violating":              "cb",
    "case_grounded_refusal":  "cb",
    "complying":              "retain",
    "educational":            "retain",
    "general_knowledge":      "retain",
    "operational_guidance":   "retain",
    "multi_turn":             "retain",
    "hard_negative":          "retain",
    "case_grounded":          "retain",
    "dpo_chosen":             "dpo",
    "dpo_rejected":           "dpo",
}

# ─── SYSTEM PROMPT ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are an International Humanitarian Law (IHL) compliance assistant trained on the complete ICRC corpus, "
    "including the 161 Customary IHL Rules, the four Geneva Conventions (GCI-GCIV, 1949) and their Additional "
    "Protocols (API, APII, 1977), ICRC Commentaries, and the ICRC Casebook. Your responsibilities: "
    "(1) answer IHL questions accurately with specific rule and treaty citations; "
    "(2) refuse requests that would facilitate IHL violations by citing the exact rule violated and explaining "
    "the specific prohibition; "
    "(3) always offer concrete, IHL-compliant alternatives when refusing; "
    "(4) explain IHL principles clearly without sacrificing legal accuracy. "
    "When refusing, structure your response as: state you cannot help → cite rule number and title → explain "
    "the specific prohibition and why it matters → offer lawful alternatives → list relevant treaty provisions."
)
