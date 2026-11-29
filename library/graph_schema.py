"""The topic map's fixed vocabulary: topic kinds, relation types, and the rules that turn the library's own
structure (infobox fields, section headings) into typed edges. Shared by the build (build_graph.py) and the app
(graph.py). No model is involved anywhere: see relate.md."""
import re
import unicodedata

KINDS = ("Condition", "Symptom", "Treatment", "Medicine", "Hazard", "Procedure", "Equipment", "Material", "Food",
         "Plant", "Animal", "Other")

RELATIONS = ("SYMPTOM_OF", "CAUSES", "RISK_FOR", "COMPLICATION_OF", "CONFUSED_WITH", "SIDE_EFFECT_OF", "TREATED_BY",
             "PREVENTS", "INTERACTS_WITH", "NOT_WITH", "NEEDS", "SUBSTITUTE_FOR", "IS_A", "PART_OF", "TOXIC_TO")
SYMMETRIC = {"CONFUSED_WITH", "INTERACTS_WITH", "NOT_WITH", "SUBSTITUTE_FOR"}

# How a topic's relations read, from its own side: (relation, "out" when the topic starts the edge, "in" when it
# ends it) -> the group heading explore_topic prints. The order here is the order the groups are printed in.
GROUPS = [
    (("SYMPTOM_OF", "in"), "Symptoms"),
    (("CAUSES", "in"), "Caused by"),
    (("RISK_FOR", "in"), "Risk factors"),
    (("TREATED_BY", "out"), "Treated by"),
    (("NOT_WITH", "any"), "Not with"),
    (("INTERACTS_WITH", "any"), "Interacts with"),
    (("SIDE_EFFECT_OF", "in"), "Side effects"),
    (("TREATED_BY", "in"), "Used for"),
    (("PREVENTS", "in"), "Prevented by"),
    (("COMPLICATION_OF", "in"), "Complications"),
    (("CONFUSED_WITH", "any"), "Can be confused with"),
    (("SYMPTOM_OF", "out"), "Symptom of"),
    (("CAUSES", "out"), "Causes"),
    (("RISK_FOR", "out"), "Raises the risk of"),
    (("SIDE_EFFECT_OF", "out"), "Side effect of"),
    (("PREVENTS", "out"), "Prevents"),
    (("COMPLICATION_OF", "out"), "Complication of"),
    (("IS_A", "out"), "Is a"),
    (("IS_A", "in"), "Kinds"),
    (("PART_OF", "out"), "Part of"),
    (("PART_OF", "in"), "Parts"),
    (("NEEDS", "out"), "Needs"),
    (("NEEDS", "in"), "Needed for"),
    (("SUBSTITUTE_FOR", "any"), "Instead of it"),
    (("TOXIC_TO", "out"), "Toxic to"),
    (("TOXIC_TO", "in"), "Poisoned by"),
]

# An infobox field -> (relation, which end the linked value is). "link" means the linked value starts the edge
# (Shivering -SYMPTOM_OF-> Hypothermia), "page" means the article does (Hypothermia -TREATED_BY-> Rewarming).
INFOBOX = {
    "symptoms": ("SYMPTOM_OF", "link"),
    "causes": ("CAUSES", "link"),
    "risk factors": ("RISK_FOR", "link"),
    "complications": ("COMPLICATION_OF", "link"),
    "treatment": ("TREATED_BY", "page"),
    "medication": ("TREATED_BY", "page"),
    "prevention": ("PREVENTS", "link"),
    "differential diagnosis": ("CONFUSED_WITH", "page"),
    "drug class": ("IS_A", "page"),
}
CONDITION_FIELDS = {"symptoms", "specialty", "differential diagnosis", "causes", "complications", "risk factors"}
MEDICINE_FIELDS = {"drug class", "atc code", "routes of administration", "trade names", "legal status"}

# Section headings -> (relation, which end a thing named under it is). Per family of sources, since the same words
# mean different things on a drug page and a condition page.
WIKI_HEADINGS = {
    "signs and symptoms": ("SYMPTOM_OF", "link"), "symptoms": ("SYMPTOM_OF", "link"),
    "symptoms and signs": ("SYMPTOM_OF", "link"), "presentation": ("SYMPTOM_OF", "link"),
    "causes": ("CAUSES", "link"), "cause": ("CAUSES", "link"), "etiology": ("CAUSES", "link"),
    "risk factors": ("RISK_FOR", "link"),
    "treatment": ("TREATED_BY", "page"), "management": ("TREATED_BY", "page"), "first aid": ("TREATED_BY", "page"),
    "treatments": ("TREATED_BY", "page"),
    "prevention": ("PREVENTS", "link"),
    "complications": ("COMPLICATION_OF", "link"),
    "differential diagnosis": ("CONFUSED_WITH", "page"),
    "adverse effects": ("SIDE_EFFECT_OF", "link"), "side effects": ("SIDE_EFFECT_OF", "link"),
    "interactions": ("INTERACTS_WITH", "page"), "drug interactions": ("INTERACTS_WITH", "page"),
    "contraindications": ("NOT_WITH", "page"),
}
# Only on a Medicine page: what it's used for are conditions it treats.
MEDICINE_HEADINGS = {"medical uses": ("TREATED_BY", "link"), "uses": ("TREATED_BY", "link")}
TEXT_HEADINGS = {
    "nhs-medicines": {
        "cautions with other medicines": ("INTERACTS_WITH", "page"),
        "common side effects": ("SIDE_EFFECT_OF", "link"), "serious side effects": ("SIDE_EFFECT_OF", "link"),
        "side effects": ("SIDE_EFFECT_OF", "link"),
        "related conditions": ("TREATED_BY", "link"),
        # the NHS puts the medicine's name in its headings ("Taking ibuprofen with other medicines")
        "re:^taking .+ with (other )?(medicines|painkillers|antidepressants|antibiotics|herbal)": ("INTERACTS_WITH",
                                                                                                   "page"),
        "re:^(cautions|things to be careful of) with other medicines": ("INTERACTS_WITH", "page"),
        "re:^what .+ (is|are) (used )?for$": ("TREATED_BY", "link"),
    },
    "medlineplus": {
        "why is this medication prescribed?": ("TREATED_BY", "link"),
        "what side effects can this medication cause?": ("SIDE_EFFECT_OF", "link"),
        "causes": ("CAUSES", "link"), "symptoms": ("SYMPTOM_OF", "link"),
        "first aid": ("TREATED_BY", "page"), "treatment": ("TREATED_BY", "page"),
        "prevention": ("PREVENTS", "link"), "do not": ("NOT_WITH", "page"),
        "possible complications": ("COMPLICATION_OF", "link"),
    },
    "wikem": {
        "differential diagnosis": ("CONFUSED_WITH", "page"), "clinical features": ("SYMPTOM_OF", "link"),
        "management": ("TREATED_BY", "page"), "treatment": ("TREATED_BY", "page"),
        "adverse reactions": ("SIDE_EFFECT_OF", "link"), "contraindications": ("NOT_WITH", "page"),
        "causes": ("CAUSES", "link"), "etiology": ("CAUSES", "link"),
    },
}
ALIAS_HEADINGS = {"alternative names", "other names"}

# Sources that are wikis with article links in their ZIM's HTML.
WIKI_SOURCES = ("wikimed", "wikipedia", "appropedia", "wikiciv", "gardenology", "energypedia")
# Wikis whose every article is a topic (Wikipedia's articles have to earn it: see graph_load.py).
FOCUS_SOURCES = ("wikimed", "wikem", "appropedia", "wikiciv", "gardenology", "energypedia")
# Sources with editorial review: one passage from them is enough to show a section edge (search.OFFICIAL).
REVIEWED = {"ready-gov", "cdc-travel", "medlineplus", "nhs-medicines", "military-medicine", "wikem",
            "medical-library", "water", "post-disaster", "food-prep", "survival-manuals", "first-aid-guides",
            "usda-canning", "risk"}

# Topics too general to be one end of a typed edge: an article exists for each, but "Death" under Hypothermia's
# "Do not" or "Endocrine system" under its causes says nothing. Normalized names (norm()).
GENERIC_TOPICS = {"death", "heart rate", "signs and symptoms", "symptom", "disease", "drug", "medication",
                  "endocrine system", "thermoregulation", "exercise", "physician", "patient", "hospital", "therapy",
                  "medicine", "health", "human body", "blood", "skin", "water"}
# The same topic under two titles that no redirect joins: a source's title -> the wiki topic it is.
SAME_TOPIC = {"giardia infection": "giardiasis", "fracture": "bone fracture"}
# A list item that says the thing is missing or weakened ("Impaired shivering", "No shivering", "Loss of appetite")
# isn't about the thing named in it.
NEGATED = re.compile(r"^(impaired|decreased|reduced|diminished|loss of|lack of|absent|absence of|no|not|without|"
                     r"inability to)\b", re.I)

# Words a question wraps a topic in ("how do I treat a burn"): left out when a whole question is looked up.
QUERY_WORDS = set("""a about after an and any are as at be best by can could did do does doing during for from get
getting has have help how i if in into is it its make making me my need of on or should so some than that the their
them then there these they this to treat treating treatment use using want was way ways we what when where which who
why will with without would you your start starting stop prevent preventing know tell safe safely cure take taking
took give giving put keep keeping much many long often okay ok more most other just also like try find buy all one out
up off again very still really go going""".split())

# Titles of films, songs and the like: a name lookup leaves them out when it also finds the thing itself ("fire" finds
# Fire, not "Fire (1996 film)").
MEDIA = re.compile(r"\((?:[^)]*\b)?(?:film|song|album|band|novel|tv series|series|video game|game|ep|single|play|"
                   r"musical|opera|magazine|newspaper|manga|anime|comics?|character|book|poem|painting|sculpture|"
                   r"rapper|singer|musician|group|duo|soundtrack|miniseries|episode|short story|journal|wrestler|"
                   r"horse|ship|company|brand)\)\s*$", re.I)

_PAREN = re.compile(r"\s*\([^)]*\)\s*$")


def norm(name):
    """A name as the topic map compares names: no accents, lower case, punctuation and underscores as spaces."""
    s = unicodedata.normalize("NFKD", name or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower().replace("_", " ")
    s = re.sub(r"[^\w()]+", " ", s)
    return " ".join(s.split())


def base(name):
    """The name without a trailing disambiguation in brackets ("mercury (element)" -> "mercury")."""
    return _PAREN.sub("", name).strip()


def variants(q):
    """The normalized forms a typed name is tried as: itself, then singular and plural."""
    q = norm(q)
    out = [q]
    if q.endswith("ies") and len(q) > 5:
        out.append(q[:-3] + "y")
    if q.endswith("es") and len(q) > 5:
        out.append(q[:-2])
    if q.endswith("s") and not q.endswith("ss") and len(q) > 4:
        out.append(q[:-1])
    if not q.endswith("s"):
        out.append(q + "s")
    return list(dict.fromkeys(out))


def heading_rule(table, heading):
    """The (relation, end) for a heading in one of the tables above, or None."""
    h = re.sub(r"\s+", " ", (heading or "").strip().lower()).rstrip(":")
    hit = table.get(h) or table.get(h.rstrip("?"))
    if hit:
        return hit
    for key, rule in table.items():
        if key.startswith("re:") and _pattern(key).search(h):
            return rule
    return None


_patterns = {}


def _pattern(key):
    if key not in _patterns:
        _patterns[key] = re.compile(key[3:])
    return _patterns[key]


def fingerprint(db, counts=None, samples=256):
    """A short hash of the library's passages, to tell a topic map built for this library from one built for another
    with the same passage count and max id. It reads `samples` passages spread over the ids (each by its primary key,
    so about 50 ms on the full library) with their place in the text files and their article's title. counts: the
    (COUNT(*), MAX(id)) of passages, when the caller has it (counting the full library takes about 0.5 s)."""
    import hashlib
    count, max_id = counts or db.execute("SELECT COUNT(*), MAX(id) FROM passages").fetchone()
    h = hashlib.blake2b(digest_size=12)
    h.update(f"{count} {max_id}".encode())
    if max_id:
        for k in range(samples):
            row = db.execute("SELECT p.id, p.doc_id, p.offset, p.length, d.title FROM passages p "
                             "LEFT JOIN docs d ON d.id = p.doc_id WHERE p.id >= ? ORDER BY p.id LIMIT 1",
                             (1 + k * (max_id - 1) // max(1, samples - 1),)).fetchone()
            h.update(repr(row).encode())
    return h.hexdigest()
