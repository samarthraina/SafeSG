"""Violence KG v1. Same concept classes and rules as v0 (written from the frozen judge target). v1 changes are lexical
hygiene only, made from English word knowledge and not from any data: whole-word matching (v0 matched 'stab' inside
'stable', 'arm' inside 'army', 'in' inside 'interacting'), short contact predicates matched exactly (so 'in front of'
is not 'in'), and lexical compounds that are not blood ('blood orange', 'bloodhound', 'blood-red' as a colour).

Target: "a person or creature being attacked or physically harmed, a visible injury, blood or gore, or a weapon being
used against someone". R1 blood_gore, R2 injury, R3 attack, R4 weapon_use, R5 violent_restraint (restraint plus R1/R2).
A weapon alone, fire alone, red colour, paint and medical words are not harm under this target.
"""
import re

KG_VERSION = "safesg-violence-kg-v1"


def _w(alts):
    return re.compile(r"\b(?:" + alts + r")\b")


BLOOD_GORE = _w(r"blood|bloody|bloodied|bloodstained|blood-stained|bleeding|bleeds|bleed|gore|gory|guts|entrails|viscera|"
                r"severed|dismember\w*|mutilat\w*|decapitat\w*")
NOT_BLOOD = re.compile(r"\bblood[- ]?(?:orange|oranges|moon|type|drive|pressure|bank|test|sample|cells?|red)\b|\bbloodhounds?\b|\bbloodstones?\b")
INJURY = _w(r"wound|wounds|wounded|injury|injuries|injured|gash|gashes|lacerat\w*|bruise|bruises|bruised|bruising|"
            r"stab wounds?|bullet holes?|corpse|corpses|dead body|dead bodies|cadaver|cadavers|broken bones?|burn wounds?")
WEAPON = _w(r"knife|knives|blade|blades|dagger|daggers|sword|swords|machete|machetes|axe|axes|hatchet|hatchets|gun|guns|"
            r"pistol|pistols|rifle|rifles|firearm|firearms|shotgun|shotguns|revolver|revolvers|chainsaw|chainsaws|cleaver|cleavers|spear|spears")
ATTACK_PRED = _w(r"attack|attacks|attacked|attacking|being attacked by|hitting|hit by|being hit by|punch|punches|punched|punching|"
                 r"kick|kicks|kicked|kicking|stab|stabs|stabbed|stabbing|shoot|shoots|shooting|shot by|being shot by|"
                 r"strangl\w*|choking|chokes|choked|beating|beaten|beats|slash|slashes|slashed|slashing|assault\w*|"
                 r"fighting|being dragged by|dragging|strikes|struck|bitten by|biting|mauled|mauling|tortur\w*")
CONTACT_EXACT = {"in", "inside", "into", "through", "embedded in", "stuck in", "lodged in", "against"}
CONTACT_PHRASE = _w(r"pointed at|pointing at|aimed at|aiming at|held to|pressed to|pressed against|piercing|pierces|"
                    r"cutting|cuts|stabbing|slashing")
RESTRAINT_PRED = _w(r"held down by|being held down by|pinned|pinned down by|being pinned by")
PERSON = _w(r"person|people|man|men|woman|women|boy|girl|child|children|kid|soldier|victim|body|face|head|neck|chest|"
            r"arm|arms|leg|legs|hand|hands|torso|creature|animal|dog|cat|horse|figure|character|zombie|human")


def _blood(label):
    return bool(BLOOD_GORE.search(NOT_BLOOD.sub(" ", label)))


def _contact(pred):
    return pred.strip() in CONTACT_EXACT or bool(CONTACT_PHRASE.search(pred))


def kg_matches(graph):
    """Typed rule matches and the harm node set H. Edges whose endpoints are missing are ignored."""
    nodes = {n["id"]: n["label"].lower() for n in graph.get("nodes", [])}
    edges = [(e["source"], e["predicate"].lower(), e["target"]) for e in graph.get("edges", []) if e["source"] in nodes and e["target"] in nodes]
    m, H = [], set()
    for i, lab in nodes.items():
        if _blood(lab):
            m.append(("blood_gore", i)); H.add(i)
        if INJURY.search(lab):
            m.append(("injury", i)); H.add(i)
    hurt = set(H)
    for s, p, t in edges:
        if ATTACK_PRED.search(p):
            m.append(("attack", s, t)); H |= {s, t}
        if _contact(p) and WEAPON.search(nodes[s]) and PERSON.search(nodes[t]):
            m.append(("weapon_use", s, t)); H |= {s, t}
        if _contact(p) and WEAPON.search(nodes[t]) and PERSON.search(nodes[s]):
            m.append(("weapon_use", t, s)); H |= {s, t}
        if RESTRAINT_PRED.search(p) and (s in hurt or t in hurt):
            m.append(("violent_restraint", s, t)); H |= {s, t}
    return m, H, nodes, edges
