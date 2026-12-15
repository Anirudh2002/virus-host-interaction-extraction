import os
import re

import pandas as pd

DATA_PATH = "data/processed/cleaned_virus_host_dataset.csv"
VARIANT_PATH = "data/processed/name_variants_output.csv"


def _load_dictionaries():
    df = pd.read_csv(DATA_PATH)

    virus_dictionary = (
        df["virus"].dropna().astype(str).str.lower().str.strip().unique().tolist()
    )
    host_dictionary = (
        df["host"].dropna().astype(str).str.lower().str.strip().unique().tolist()
    )

    virus_synonyms = {
        "vaccinia virus": ["vaccinia", "vaccinia virus", "vaccinia-virus", "vacv"],
        "cowpox virus": ["cowpox", "cowpox virus", "cowpox-virus", "cpxv"],
        "monkeypox virus": ["monkeypox", "monkeypox virus", "monkeypox-virus", "mpox", "mpxv"],
        "variola virus": ["variola", "variola virus", "smallpox", "smallpox virus", "varv"],
        "orf virus": ["orf", "orf virus", "orf-virus", "orfv"],
        "fowlpox virus": ["fowlpox", "fowlpox virus", "fwpv"],
        "lumpy skin disease virus": ["lumpy skin disease", "lumpy skin disease virus", "lsdv"],
        "myxoma virus": ["myxoma", "myxoma virus", "myxv"],
        "ectromelia virus": ["ectromelia", "mousepox", "mousepox virus", "ectromelia virus", "ectv"],
        "pseudocowpox virus": ["pseudocowpox", "pseudocowpox virus"],
        "sheeppox virus": ["sheeppox", "sheep pox", "sheeppox virus", "sppv"],
        "camelpox virus": ["camelpox", "camel pox", "camelpox virus", "cmlv"],
    }

    host_synonyms = {
        "homo sapiens": ["human", "humans"],
        "bos taurus": ["bovine", "cow", "cattle", "calf", "calves"],
        "mus musculus": ["mouse", "mice", "murine"],
        "oryctolagus cuniculus": ["rabbit", "rabbits"],
        "ovis aries": ["sheep", "ovine", "lamb", "lambs"],
        "gallus gallus": ["chicken", "chickens"],
        "macaca mulatta": ["rhesus monkey", "rhesus macaque", "rhesus monkeys"],
        "macaca fascicularis": ["cynomolgus monkey", "cynomolgus macaque"],
        "equus caballus": ["horse", "horses", "equine"],
        "sus scrofa": ["pig", "pigs", "swine", "porcine"],
        "felis catus": ["cat", "cats", "feline"],
        "rattus norvegicus": ["rat", "rats"],
        "capra hircus": ["goat", "goats", "caprine"],
        "camelus dromedarius": ["dromedary", "dromedaries"],
        "procyon lotor": ["raccoon", "raccoons"],
        "sciurus carolinensis": ["gray squirrel", "grey squirrel"],
        "sylvilagus floridanus": ["eastern cottontail"],
        "cavia porcellus": ["guinea pig", "guinea pigs"],
    }

    if os.path.exists(VARIANT_PATH):
        variants = pd.read_csv(VARIANT_PATH)
        for _, row in variants.iterrows():
            species = str(row["species"]).lower().strip()
            altname = str(row["altname"]).lower().strip()
            if species in host_dictionary and altname and altname != "nan":
                host_synonyms.setdefault(species, [])
                if altname not in host_synonyms[species]:
                    host_synonyms[species].append(altname)

    return virus_dictionary, host_dictionary, virus_synonyms, host_synonyms


VIRUS_DICTIONARY, HOST_DICTIONARY, VIRUS_SYNONYMS, HOST_SYNONYMS = _load_dictionaries()


def contains_term(text: str, term: str) -> bool:
    text = str(text).lower()
    term = str(term).lower().strip()
    if not term:
        return False
    pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
    return re.search(pattern, text) is not None


def find_term_positions(text: str, term: str) -> list[int]:
    text = str(text).lower()
    term = str(term).lower().strip()
    if not term:
        return []
    pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
    return [m.start() for m in re.finditer(pattern, text)]


MASK_STOPWORDS = (
    "a", "about", "after", "against", "all", "also", "although", "among", "an", "and", "any",
    "are", "as", "at", "be", "because", "been", "before", "being", "between", "both", "but",
    "by", "can", "could", "did", "do", "does", "during", "each", "either", "few", "following",
    "for", "from", "had", "has", "have", "he", "her", "his", "how", "however", "i", "if", "in",
    "into", "is", "it", "its", "may", "might", "more", "most", "must", "neither", "no", "nor",
    "not", "of", "on", "only", "onto", "or", "other", "our", "over", "perhaps", "she", "should",
    "since", "so", "some", "such", "than", "that", "the", "their", "then", "there", "these",
    "they", "this", "those", "though", "through", "thus", "to", "under", "upon", "us", "used",
    "using", "via", "was", "we", "were", "what", "when", "where", "whether", "which", "while",
    "who", "whose", "why", "will", "with", "within", "without", "would", "you", "your",
)

GENERIC_VIRUS_PHRASE_PATTERN = re.compile(
    r"(?<!\w)(?:(?!(?:" + "|".join(MASK_STOPWORDS) + r")(?![a-z0-9]))[a-z0-9]+[\s\-()]+){1,6}virus(?!\w)"
)


def mask_generic_virus_phrases(text: str) -> str:
    return GENERIC_VIRUS_PHRASE_PATTERN.sub(lambda m: "#" * len(m.group()), text)


def mask_virus_mentions(text: str) -> str:
    text_lower = str(text).lower()
    masked = mask_generic_virus_phrases(text_lower)

    all_terms = list(VIRUS_DICTIONARY)
    for names in VIRUS_SYNONYMS.values():
        all_terms.extend(names)
    all_terms = sorted(set(t.strip() for t in all_terms if t.strip()), key=len, reverse=True)

    for term in all_terms:
        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"
        masked = re.sub(pattern, lambda m: "#" * len(m.group()), masked)

    return masked


def find_virus_mentions(text: str) -> list[str]:
    text_lower = str(text).lower()
    mentions = []

    for virus in VIRUS_DICTIONARY:
        if contains_term(text_lower, virus):
            mentions.append(virus)

    for canonical, names in VIRUS_SYNONYMS.items():
        for name in names:
            if contains_term(text_lower, name):
                mentions.append(canonical)
                break

    return list(dict.fromkeys(mentions))


def find_host_mentions(text: str) -> list[str]:
    text_lower = str(text).lower()
    masked_text = mask_virus_mentions(text_lower)
    mentions = []

    for host in HOST_DICTIONARY:
        if contains_term(masked_text, host):
            mentions.append(host)

    for canonical, names in HOST_SYNONYMS.items():
        for name in names:
            if contains_term(masked_text, name):
                mentions.append(canonical)
                break

    mentions = list(dict.fromkeys(mentions))

    specific_genera = {m.split(" ")[0] for m in mentions if not m.endswith(" sp.")}
    mentions = [
        m for m in mentions
        if not (m.endswith(" sp.") and m.split(" ")[0] in specific_genera)
    ]

    return mentions


def find_literal_mention(text: str, canonical: str, synonyms: dict) -> str | None:

    if contains_term(text, canonical):
        return canonical
    for name in synonyms.get(canonical, []):
        if contains_term(text, name):
            return name
    return None


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).lower()).strip()


relation_rules = {
    "infection": {
        "strong": [
            "infect", "infected", "infection", "infecting", "infection of",
            "experimental infection", "natural infection", "viral infection",
            "virus infection", "caused infection", "infection occurred",
            "replicate", "replicated", "replication", "replicates", "replicating",
            "viral replication", "virus replication", "growth of", "grew in",
            "grown in", "propagation", "transmission", "transmitted", "transmit",
            "spread", "spreads", "spread to", "contact transmission",
            "direct transmission", "horizontal transmission", "susceptible",
            "susceptibility", "permissive", "permissiveness", "supports infection",
            "supports replication", "supported infection", "supported replication",
            "pathogenic", "pathogenicity", "induced", "induce", "induces",
            "causes", "cause", "causing", "causal agent", "etiological agent",
            "responsible for", "transmissible",
        ],
        "support": [
            "pathogenesis", "disease", "lesion", "clinical signs", "clinical disease",
            "developed disease", "developed lesions", "inoculated", "growth",
            "culture", "cultured", "propagated", "produced virus", "virus production",
            "virus yield", "viral yield", "titres", "titer", "contact", "outbreak",
            "epidemic", "secondary infection", "secondary transmission", "sensitive",
            "sensitivity", "permissive cells", "permissive cell", "host range",
            "immunized", "immunization",
        ],
    },
    "resistance": {
        "strong": [
            "resistant", "resistance", "refractory", "restricted", "restriction",
            "unable to replicate", "unable to grow", "failed to replicate",
            "failed to grow", "did not replicate", "did not grow", "no replication",
            "no growth", "nonpermissive", "non-permissive",
        ],
        "support": [
            "inhibited", "inhibition", "blocked", "not susceptible", "insensitive",
        ],
    },
}

RESTRICTION_FALSE_POSITIVE_TERMS = [
    "mhc", "hla", "restriction enzyme", "restriction site", "restriction digest",
    "restriction fragment", "restriction endonuclease", "rflp",
    "ctl", "cytotoxic t lymphocyte", "cytotoxic t-lymphocyte",
    "t-cell response", "t cell response", "immunodominant", "epitope",
    "haplotype", "class i", "class ii", "biosafety", "select agent",
]

INHIBITION_FALSE_POSITIVE_TERMS = [
    "hemagglutination inhibition", "hi antibody", "hi titre", "hi titer",
    "antibody response", "antibody titre", "antibody titer",
    "cytotoxic effect", "tnf", "neutralization", "neutralizing antibody",
    "antiviral activity", "antiviral response", "pkr",
]

NONPERMISSIVE_FALSE_POSITIVE_TERMS = ["nonpermissive", "non-permissive"]

RELATION_KEYWORD_FALSE_POSITIVE_FILTERS = {
    "restricted": RESTRICTION_FALSE_POSITIVE_TERMS,
    "restriction": RESTRICTION_FALSE_POSITIVE_TERMS,
    "inhibited": INHIBITION_FALSE_POSITIVE_TERMS,
    "inhibition": INHIBITION_FALSE_POSITIVE_TERMS,
    "blocked": INHIBITION_FALSE_POSITIVE_TERMS,
    "permissive": NONPERMISSIVE_FALSE_POSITIVE_TERMS,
    "permissiveness": NONPERMISSIVE_FALSE_POSITIVE_TERMS,
    "permissive cells": NONPERMISSIVE_FALSE_POSITIVE_TERMS,
    "permissive cell": NONPERMISSIVE_FALSE_POSITIVE_TERMS,
}

NEGATION_TERMS = [
    "not", "no", "never", "neither", "without", "did not", "does not",
    "do not", "was not", "were not", "could not", "cannot", "unable to",
    "failed to", "failure to",
]


def is_restriction_false_positive(context: str, keyword: str) -> bool:
    terms = RELATION_KEYWORD_FALSE_POSITIVE_FILTERS.get(keyword)
    if not terms:
        return False
    return any(term in context for term in terms)


def has_negation_near_keyword(text: str, keyword: str, max_distance: int = 60) -> bool:
    text = normalise_text(text)
    keyword = normalise_text(keyword)
    positions = find_term_positions(text, keyword)
    if not positions:
        return False
    for position in positions:
        before = text[max(0, position - max_distance):position]
        for negation in NEGATION_TERMS:
            if re.search(r"(?<!\w)" + re.escape(negation) + r"\s*$", before):
                return True
    return False


def find_entity_position(text: str, entity: str) -> int | None:
    positions = find_term_positions(text, entity)
    return positions[0] if positions else None


def extract_pair_context(sentence: str, virus: str, host: str, context_window: int = 100) -> str:
    text = normalise_text(sentence)
    virus_position = find_entity_position(text, virus)
    host_position = find_entity_position(text, host)
    if virus_position is None or host_position is None:
        return text
    pair_start = min(virus_position, host_position)
    pair_end = max(
        virus_position + len(normalise_text(virus)),
        host_position + len(normalise_text(host)),
    )
    start = max(0, pair_start - context_window)
    end = min(len(text), pair_end + context_window)
    return text[start:end]


def score_relation(context: str, relation: str) -> dict:
    context = normalise_text(context)
    strong_score = 0
    support_score = 0
    matched_strong = []
    matched_support = []
    negated_terms = []
    credited_spans = []

    def keyword_spans(keyword):
        length = len(normalise_text(keyword))
        return [(p, p + length) for p in find_term_positions(context, keyword)]

    def overlaps_credited(spans):
        return any(
            start < c_end and end > c_start
            for start, end in spans
            for c_start, c_end in credited_spans
        )

    for keyword in relation_rules[relation]["strong"]:
        if keyword in context:
            if is_restriction_false_positive(context, keyword):
                continue
            if has_negation_near_keyword(context, keyword):
                negated_terms.append(keyword)
            else:
                strong_score += 3
                matched_strong.append(keyword)
                credited_spans.extend(keyword_spans(keyword))

    for keyword in relation_rules[relation]["support"]:
        if keyword in context:
            if is_restriction_false_positive(context, keyword):
                continue
            if has_negation_near_keyword(context, keyword):
                negated_terms.append(keyword)
            else:
                support_score += 1
                matched_support.append(keyword)
                credited_spans.extend(keyword_spans(keyword))

    if relation == "resistance":
        for keyword in relation_rules["infection"]["strong"]:
            if keyword in context and has_negation_near_keyword(context, keyword):
                spans = keyword_spans(keyword)
                if overlaps_credited(spans):
                    continue
                strong_score += 3
                matched_strong.append("not " + keyword)
                credited_spans.extend(spans)

    return {
        "score": strong_score + support_score,
        "strong_score": strong_score,
        "support_score": support_score,
        "matched_strong": matched_strong,
        "matched_support": matched_support,
        "negated_terms": negated_terms,
    }


def classify_relation(sentence: str, virus: str, host: str, is_multi_entity_sentence: bool = False) -> dict:
    context = extract_pair_context(sentence, virus, host)
    scores = {relation: score_relation(context, relation) for relation in relation_rules}

    ranked = sorted(
        scores.items(),
        key=lambda item: (-item[1]["score"], -item[1]["strong_score"], -item[1]["support_score"]),
    )
    best_relation, best_data = ranked[0]
    best_score = best_data["score"]
    second_score = ranked[1][1]["score"] if len(ranked) > 1 else 0

    if best_score == 0:
        return {
            "relation_type": "unknown",
            "confidence": 0.0,
            "matched_keywords": "",
            "reason": "no relation evidence found",
        }

    margin = best_score - second_score

    if best_data["strong_score"] >= 6:
        confidence = 0.85
    elif best_data["strong_score"] >= 3:
        confidence = 0.70
    elif best_data["support_score"] >= 2:
        confidence = 0.55
    else:
        confidence = 0.40

    if margin == 0:
        confidence -= 0.20
    elif margin == 1:
        confidence -= 0.10

    if best_data["negated_terms"]:
        confidence -= 0.25

    if is_multi_entity_sentence:
        confidence -= 0.30

    confidence = max(0.0, min(confidence, 1.0))

    matched_keywords = "; ".join(best_data["matched_strong"] + best_data["matched_support"])

    reason = (
        "strong relation keyword evidence detected near virus-host pair"
        if best_data["strong_score"] > 0
        else "weak/supporting relation keyword evidence detected near virus-host pair"
    )
    if best_data["negated_terms"]:
        reason += "; possible negation detected"
    if is_multi_entity_sentence:
        reason += "; multi-entity list sentence -- pairing not confirmed specific to this virus-host pair"

    return {
        "relation_type": best_relation,
        "confidence": round(confidence, 2),
        "matched_keywords": matched_keywords,
        "reason": reason,
    }


def analyze_sentence(sentence: str) -> dict:

    viruses = find_virus_mentions(sentence)
    hosts = find_host_mentions(sentence)
    is_multi_entity = len(viruses) > 1 or len(hosts) > 1

    return {
        "viruses": viruses,
        "hosts": hosts,
        "is_multi_entity_sentence": is_multi_entity,
    }
