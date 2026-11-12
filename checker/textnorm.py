"""Text normalisation applied to every transcript before words are compared.

Harmless differences are removed so that only real differences remain:
  - capitalisation and punctuation
  - numbers written as digits or as words (17 / seventeen, 1,500, 1995, 17th, 3.5, 50%, 5 pounds)
  - British and American spelling (colour / color, realise / realize, centre / center)
  - contractions such as "gonna" / "going to"
  - hesitations such as "um" and "er" (removed by the caller)

Every rule maps a form to one canonical form, so applying the same rules to both sides of a comparison makes equivalent forms equal.
"""
import difflib
import re

FILLERS = {"um", "umm", "uh", "uhh", "er", "erm", "ah", "hmm", "hm", "mm", "mmm", "uhm", "eh"}

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
         "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = (("billion", 10 ** 9), ("million", 10 ** 6), ("thousand", 1000))
_MULTIPLIERS = {"hundred", "thousand", "million", "billion"}
_SMALL_NUMBER_WORDS = set(_ONES[1:]) | set(_TENS[2:])
_ORDINAL_IRREGULAR = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth", "twelve": "twelfth"}
_CURRENCY = {"\u00a3": ("pound", "pounds"), "$": ("dollar", "dollars"), "\u20ac": ("euro", "euros")}
_MAX_DIGITS = 12

CONTRACTIONS = {
    "gonna": "going to", "wanna": "want to", "gotta": "got to", "cannot": "can not",
    "ok": "okay", "kinda": "kind of", "sorta": "sort of", "lemme": "let me", "gimme": "give me",
}

_APOS = str.maketrans({"\u2019": "'", "\u2018": "'", "`": "'", "\u00b4": "'"})
_EDGE = " .,;:!?\"()[]{}\u201c\u201d\u00ab\u00bb"

_OUR_STEMS = ("colour", "favour", "honour", "neighbour", "labour", "behaviour", "humour", "flavour", "harbour", "rumour", "vapour", "savour", "tumour",
              "endeavour", "armour", "odour", "parlour", "rigour", "vigour", "valour", "clamour", "splendour", "demeanour", "candour", "saviour",
              "fervour", "succour", "arbour", "ardour", "rancour")
_OUR_ENDINGS = ("", "s", "ed", "ing", "ful", "less", "able", "ably", "ite", "ites", "ist", "ists", "y", "ies", "er", "ers", "al", "hood", "hoods")
_RE_STEMS = ("centr", "theatr", "metr", "litr", "fibr", "calibr", "sombr", "spectr", "lustr", "meagr", "sabr", "kilometr", "millimetr", "centimetr")
_ISE_STEMS = ("real", "recogn", "organ", "apolog", "critic", "emphas", "summar", "special", "familiar", "memor", "civil", "normal", "social", "hospital",
              "author", "categor", "character", "final", "general", "global", "legal", "maxim", "minim", "mobil", "modern", "neutral", "optim", "patron",
              "penal", "priorit", "public", "random", "rational", "revolution", "sanit", "standard", "stabil", "sympath", "symbol", "terror", "util",
              "visual", "vocal", "capital", "colon", "commercial", "crystall", "custom", "digit", "econom", "equal", "fertil", "harmon", "ideal",
              "immun", "industrial", "item", "legitim", "local", "material", "mechan", "mesmer", "militar", "monopol", "national", "natural",
              "pasteur", "personal", "polar", "popular", "privat", "regular", "scrutin", "sensit", "steril", "subsid", "synchron", "synthes",
              "tantal", "theor", "traumat", "urban", "vandal", "verbal", "victim", "hypnot", "jeopard", "ostrac", "pressur", "idol", "union",
              "western")
_ISE_ENDINGS = (("ise", "ize"), ("ises", "izes"), ("ised", "ized"), ("ising", "izing"), ("isation", "ization"), ("isations", "izations"),
                ("iser", "izer"), ("isers", "izers"), ("isable", "izable"))
_YSE_STEMS = ("anal", "paral", "catal", "dial", "electrol")
_LL_STEMS = ("travel", "cancel", "label", "model", "counsel", "level", "fuel", "signal", "total", "tunnel", "unravel", "equal", "channel", "quarrel",
             "marvel", "shovel", "rival", "pedal", "panel", "parcel", "dial", "duel", "jewel", "grovel", "kennel", "chisel", "snorkel", "libel", "swivel")
_LL_ENDINGS = (("led", "ed"), ("ling", "ing"), ("ler", "er"), ("lers", "ers"), ("lor", "or"), ("lors", "ors"), ("lous", "ous"), ("lously", "ously"))
_OTHER_SPELLINGS = {
    "manoeuvre": "maneuver", "manoeuvres": "maneuvers", "manoeuvred": "maneuvered", "manoeuvring": "maneuvering",
    "jewellery": "jewelry", "woollen": "woolen", "skilful": "skillful", "wilful": "willful", "fulfil": "fulfill", "fulfils": "fulfills",
    "fulfilment": "fulfillment", "enrol": "enroll", "enrols": "enrolls", "enrolment": "enrollment", "instal": "install", "instals": "installs",
    "instalment": "installment", "appal": "appall", "distil": "distill", "instil": "instill", "enthral": "enthrall", "tranquillity": "tranquility",
    "anaemia": "anemia", "anaemic": "anemic", "anaesthetic": "anesthetic", "anaesthetics": "anesthetics", "anaesthesia": "anesthesia",
    "anaesthetist": "anesthetist", "paediatric": "pediatric", "paediatrics": "pediatrics", "paediatrician": "pediatrician",
    "orthopaedic": "orthopedic", "gynaecology": "gynecology", "gynaecologist": "gynecologist", "gynaecological": "gynecological",
    "oesophagus": "esophagus", "oestrogen": "estrogen", "foetus": "fetus", "foetal": "fetal", "haemorrhage": "hemorrhage",
    "haemoglobin": "hemoglobin", "haematology": "hematology", "leukaemia": "leukemia", "septicaemia": "septicemia", "ischaemia": "ischemia",
    "diarrhoea": "diarrhea", "dyspnoea": "dyspnea", "oedema": "edema", "faeces": "feces", "encyclopaedia": "encyclopedia",
    "archaeology": "archeology", "archaeological": "archeological", "mediaeval": "medieval",
    "grey": "gray", "greys": "grays", "greying": "graying", "greyish": "grayish", "tyre": "tire", "tyres": "tires", "kerb": "curb", "kerbs": "curbs",
    "plough": "plow", "ploughs": "plows", "ploughed": "plowed", "ploughing": "plowing", "aluminium": "aluminum", "mum": "mom", "mums": "moms",
    "mummy": "mommy", "programme": "program", "programmes": "programs", "pyjamas": "pajamas", "pyjama": "pajama", "sceptic": "skeptic",
    "sceptics": "skeptics", "sceptical": "skeptical", "scepticism": "skepticism", "draught": "draft", "draughts": "drafts", "draughty": "drafty",
    "moustache": "mustache", "ageing": "aging", "judgement": "judgment", "judgements": "judgments", "acknowledgement": "acknowledgment",
    "sulphur": "sulfur", "sulphate": "sulfate", "sulphuric": "sulfuric", "cosy": "cozy", "doughnut": "donut", "doughnuts": "donuts",
    "artefact": "artifact", "artefacts": "artifacts", "mould": "mold", "moulds": "molds", "moulded": "molded", "moulding": "molding",
    "mouldy": "moldy", "smoulder": "smolder", "smouldering": "smoldering", "gaol": "jail", "gaoler": "jailer", "whilst": "while",
    "amongst": "among", "learnt": "learned", "spelt": "spelled", "burnt": "burned", "dreamt": "dreamed", "spoilt": "spoiled", "smelt": "smelled",
    "leapt": "leaped", "towards": "toward", "afterwards": "afterward", "licence": "license", "licences": "licenses", "licenced": "licensed",
    "licencing": "licensing", "practise": "practice", "practises": "practices", "practised": "practiced", "practising": "practicing",
    "defence": "defense", "defences": "defenses", "defenceless": "defenseless", "offence": "offense", "offences": "offenses", "pretence": "pretense",
    "catalogue": "catalog", "catalogues": "catalogs", "catalogued": "cataloged", "cataloguing": "cataloging", "dialogue": "dialog",
    "dialogues": "dialogs", "analogue": "analog", "analogues": "analogs", "enquire": "inquire", "enquires": "inquires", "enquired": "inquired",
    "enquiring": "inquiring", "enquiry": "inquiry", "enquiries": "inquiries", "aeroplane": "airplane", "aeroplanes": "airplanes",
    "speciality": "specialty", "specialities": "specialties", "focussed": "focused", "focussing": "focusing", "yoghurt": "yogurt",
    "yoghurts": "yogurts", "sceptre": "scepter", "maths": "math", "nought": "zero",
}


def _build_spelling():
    """Map British spellings to the American spelling. American spellings are left as they are."""
    table = {}
    for stem in _OUR_STEMS:
        for end in _OUR_ENDINGS:
            table[stem + end] = stem.replace("our", "or") + end
    for stem in _RE_STEMS:
        american = stem[:-1] + "er"
        for uk_end, us_end in (("e", ""), ("es", "s"), ("ed", "ed"), ("ing", "ing")):
            table[stem + uk_end] = american + us_end
    for stem in _ISE_STEMS:
        for uk_end, us_end in _ISE_ENDINGS:
            table[stem + uk_end] = stem + us_end
    for stem in _YSE_STEMS:
        for uk_end, us_end in (("yse", "yze"), ("ysed", "yzed"), ("ysing", "yzing")):
            table[stem + uk_end] = stem + us_end
    for stem in _LL_STEMS:
        for uk_end, us_end in _LL_ENDINGS:
            table[stem + uk_end] = stem + us_end
    table.update(_OTHER_SPELLINGS)
    return {k: v for k, v in table.items() if k != v}


SPELLING = _build_spelling()


def number_to_words(n):
    """A whole number from 0 to 999 as words, without 'and': 123 -> 'one hundred twenty three'."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + ("" if o == 0 else " " + _ONES[o])
    h, r = divmod(n, 100)
    return _ONES[h] + " hundred" + ("" if r == 0 else " " + number_to_words(r))


def cardinal_words(n):
    """A whole number below a trillion as words, without 'and': 1500 -> 'one thousand five hundred'."""
    if n < 1000:
        return number_to_words(n)
    parts = []
    for name, size in _SCALES:
        count, n = divmod(n, size)
        if count:
            parts.append(number_to_words(count) + " " + name)
    if n:
        parts.append(number_to_words(n))
    return " ".join(parts)


def year_words(n):
    """A number read as a year: 1995 -> 'nineteen ninety five', 1905 -> 'nineteen oh five', 1900 -> 'nineteen hundred'."""
    hi, lo = divmod(n, 100)
    if lo == 0:
        return number_to_words(hi) + " hundred"
    if lo < 10:
        return number_to_words(hi) + " oh " + _ONES[lo]
    return number_to_words(hi) + " " + number_to_words(lo)


def integer_words(n, plain=False):
    """Words for a written whole number. A four-digit number from 1100 to 1999 or from 2010 to 2099 is read as a year unless
    it was written with a thousands separator or a decimal part (``plain``)."""
    if not plain and (1100 <= n <= 1999 or 2010 <= n <= 2099):
        return year_words(n)
    return cardinal_words(n)


def ordinal_words(n):
    words = cardinal_words(n).split()
    last = words[-1]
    if last in _ORDINAL_IRREGULAR:
        words[-1] = _ORDINAL_IRREGULAR[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return words


def _plural_tens(word):
    return word[:-1] + "ies" if word.endswith("y") else word + "s"


def _digits_ok(digits):
    return 0 < len(digits) <= _MAX_DIGITS and not (len(digits) > 1 and digits.startswith("0"))


def _plain_number(whole, fraction):
    digits = whole.replace(",", "")
    if not _digits_ok(digits):
        return None
    words = integer_words(int(digits), plain="," in whole or bool(fraction)).split()
    if fraction:
        words += ["point"] + [_ONES[int(d)] for d in fraction]
    return words


def _number_token(core):
    """The words for a token that is a written number in one of its common forms, or None when it is not one."""
    m = re.fullmatch(r"([\u00a3$\u20ac])(\d[\d,]*)(?:\.(\d+))?", core)
    if m:
        major_text = m.group(2).replace(",", "")
        if not _digits_ok(major_text):
            return None
        major = int(major_text)
        one, many = _CURRENCY[m.group(1)]
        words = cardinal_words(major).split() + [one if major == 1 else many]
        if m.group(3) and len(m.group(3)) == 2 and m.group(3) != "00":
            words += cardinal_words(int(m.group(3))).split()
        return words
    m = re.fullmatch(r"(\d[\d,]*)(?:\.(\d+))?%", core)
    if m:
        words = _plain_number(m.group(1), m.group(2))
        return words + ["percent"] if words else None
    m = re.fullmatch(r"(\d[\d,]*)(st|nd|rd|th)", core)
    if m:
        digits = m.group(1).replace(",", "")
        return ordinal_words(int(digits)) if _digits_ok(digits) else None
    m = re.fullmatch(r"(\d{2}|\d{4})'?s", core)
    if m:
        value = m.group(1)
        if not value.endswith("0"):
            return None
        if len(value) == 2 and 20 <= int(value) <= 90:
            return [_plural_tens(_TENS[int(value) // 10])]
        if len(value) == 4 and 1700 <= int(value) <= 2090 and int(value[2]) >= 2:
            return number_to_words(int(value[:2])).split() + [_plural_tens(_TENS[int(value[2])])]
        return None
    m = re.fullmatch(r"(\d{1,2})(am|pm)", core)
    if m:
        return cardinal_words(int(m.group(1))).split() + [m.group(2)]
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(am|pm)?", core)
    if m and int(m.group(1)) < 25 and int(m.group(2)) < 60:
        minutes = int(m.group(2))
        words = cardinal_words(int(m.group(1))).split()
        if minutes:
            words += (["oh"] if minutes < 10 else []) + number_to_words(minutes).split()
        return words + ([m.group(3)] if m.group(3) else [])
    m = re.fullmatch(r"(\d[\d,]*)(?:\.(\d+))?", core)
    if m:
        return _plain_number(m.group(1), m.group(2))
    return None


def normalise_word(raw):
    """The normalised words that one raw token stands for (possibly none, possibly several)."""
    s = raw.translate(_APOS).lower()
    core = s.strip(_EDGE).lstrip("'")
    if core and (core[0].isdigit() or core[0] in _CURRENCY):
        words = _number_token(core)
        if words is not None:
            return words
    s = s.replace("&", " and ")
    s = re.sub(r"[^\w'\- ]+", " ", s).replace("_", " ")
    out = []
    for part in re.split(r"[\s\-]+", s):
        part = part.strip("'")
        if not part:
            continue
        if part in CONTRACTIONS:
            out.extend(CONTRACTIONS[part].split())
        elif part.isdigit() and _digits_ok(part):
            out.extend(integer_words(int(part)).split())
        elif part.endswith("'s") and part[:-2] in SPELLING:
            out.append(SPELLING[part[:-2]] + "'s")
        else:
            out.append(SPELLING.get(part, part))
    return out


def finish_sequence(words, owner):
    """Rules that need the neighbouring words: 'a hundred' = 'one hundred', 'hundred and five' = 'hundred five',
    'two thousand and twenty' = 'twenty twenty'. Returns the new (words, owner)."""
    words = list(words)
    for i in range(len(words) - 1):
        if words[i] == "a" and words[i + 1] in _MULTIPLIERS:
            words[i] = "one"
    kept_w, kept_o = [], []
    for i, w in enumerate(words):
        if w == "and" and 0 < i < len(words) - 1 and words[i - 1] in _MULTIPLIERS and words[i + 1] in _SMALL_NUMBER_WORDS:
            continue
        kept_w.append(w)
        kept_o.append(owner[i])
    out_w, out_o, i = [], [], 0
    while i < len(kept_w):
        if (kept_w[i] == "two" and i + 2 < len(kept_w) and kept_w[i + 1] == "thousand"
                and kept_w[i + 2] in _SMALL_NUMBER_WORDS and kept_w[i + 2] not in _ONES[1:10]):
            out_w.append("twenty")
            out_o.append(kept_o[i])
            i += 2
            continue
        out_w.append(kept_w[i])
        out_o.append(kept_o[i])
        i += 1
    return out_w, out_o


def similar(a, b):
    """Spelling similarity between two words, from 0 to 1."""
    return difflib.SequenceMatcher(None, a, b).ratio()
