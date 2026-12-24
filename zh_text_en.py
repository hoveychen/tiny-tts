"""Mixed Chinese + English words/acronyms/letters -> phoneme string / ids for the zh model trained on mixed speech.
= zh_text.py (numbers) + English. English parts are cut out BEFORE misaki's TextNormalizer (it turns iPhone into iP小时one),
phonemized with misaki English (US), and joined to the Chinese part with "/" (word separator, no pause).
Needs misaki[zh], misaki[en] + spaCy en_core_web_sm; espeak (optional) only for English words missing from misaki's dictionary."""
import re
from zh_text import _pre, normalize as _norm_zh
LET = dict(A="ˈA", B="bˈi", C="sˈi", D="dˈi", E="ˈi", F="ˈɛf", G="ʤˈi", H="ˈAʧ", I="ˈI", J="ʤˈA", K="kˈA", L="ˈɛl", M="ˈɛm", N="ˈɛn", O="ˈO", P="pˈi",
           Q="kjˈu", R="ˈɑɹ", S="ˈɛs", T="tˈi", U="jˈu", V="vˈi", W="dˈʌbᵊlju", X="ˈɛks", Y="wˈI", Z="zˈi")
LEX = {"wifi": "wˈIfˌI", "app": "ˈæp", "apps": "ˈæps", "ios": "ˌIOˈɛs", "macos": "mˌækˌOˈɛs", "github": "ɡˈɪthˌʌb", "ok": "ˌOkˈA", "chatgpt": "ʧˌætʤˌipˌitˈi", "iphone": "ˈIfˌOn",
       "ipad": "ˈIpˌæd", "vlog": "vlˈɑɡ", "qq": "kjˌukjˈu", "covid": "kˈOvɪd",
       "soho": "sˈOhˌO", "json": "ʤˈAsˌɑn", "pos": "pˈOz", "fifa": "fˈifə"}
CAPW = set("NASA NATO IMAX VISA SIM GIF OPPO VIVO JAVA LOGO DEMO BUG RAP IKEA ZARA NIKE COVID ZOOM WORD EXCEL OFFER PASS COOL HIGH VLOG WIFI APP OK QQ IOS UNIQLO TOEFL ROM RAM".split())
UNIT = {"kg": "公斤", "km": "公里", "cm": "厘米", "mm": "毫米", "ml": "毫升", "mL": "毫升", "m": "米", "g": "克", "mg": "毫克", "km/h": "公里每小时"}
WORD = r"[A-Za-z]+(?:['’][A-Za-z]+)*"
_en = _zh = None
def spell(w):
    o = [LET[c] for c in w.upper() if c in LET]
    return "".join(x.replace("ˈ", "ˌ") for x in o[:-1]) + o[-1]
def en_word(w):
    """one English token -> phonemes"""
    global _en
    if len(w) == 1: return spell(w)
    if w.lower() in LEX: return LEX[w.lower()]
    if w.isupper() and w not in CAPW and len(w) <= 5: return spell(w)
    m = re.fullmatch(r"([A-Z]{2,5})s", w)
    if m and m[1] not in CAPW: return spell(m[1]) + "z"
    if _en is None:
        from misaki import en
        try:
            from misaki import espeak; fb = espeak.EspeakFallback(british=False)
        except Exception: fb = None
        _en = en.G2P(trf=False, british=False, fallback=fb)
    p = _en(w.lower() if w.isupper() else w)[0]
    if "❓" in p or not p.strip():
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", w)
        return "".join(en_word(x) for x in parts) if len(parts) > 1 else spell(w)
    return p.replace(" ", "")
def segments(t):
    """[(is_english, text)] after number normalization; Chinese segments are plain spoken Chinese"""
    t = t.translate({ord(c): ord(c) - 0xFEE0 for c in map(chr, list(range(0xFF21, 0xFF3B)) + list(range(0xFF41, 0xFF5B)))})
    t = re.sub(r"(?<=\d)\s*(km/h|kg|km|cm|mm|ml|mL|mg|m|g)(?![A-Za-z])", lambda m: UNIT[m[1]], t)
    t = re.sub(r"(?<=[A-Za-z])\+\+", "加加", t); t = re.sub(r"(?<=[A-Za-z])[-_./&·](?=[A-Za-z0-9])", " ", t); t = re.sub(r"(?<=\d)-(?=[A-Za-z])", "", t)
    t = re.sub(r"(?<![A-Za-z])Wi Fi(?![A-Za-z])", "WiFi", t, flags=re.I); t = re.sub(r"(?<![A-Za-z])[Ee] mail(?![A-Za-z])", "email", t)
    t = re.sub(r"(?<![\d.])(\d+)\.0(?![\d.])", lambda m: ("二" if m[1] == "2" else m[1]) + "点零", t); t = re.sub(r"(?<=[A-Za-z])2(?!\d)", "二", t); t = _pre(t); out = []
    for m in re.finditer(rf"({WORD})|([^A-Za-z]+)", t):
        if m[1]: out.append((True, m[1]))
        elif m[2].strip(): out.append((False, _norm_zh(m[2].strip()) or m[2].strip()))
    return out
def _zps(s):
    global _zh
    if _zh is None:
        from misaki import zh
        _zh = zh.ZHG2P(version="1.1", en_callable=None)
    ps = _zh(s)[0]
    return re.sub(r"ㄏㄞ2(/?)ㄉㄜ5", r"ㄏㄞ2\1ㄉㄟ3", ps) if re.search(r"还得(?![清起了上])", s) else ps
def phonemize(t, spans=False):
    """phoneme string; spans=True also returns [(word, start, end)] of every English word in it"""
    ps = ""; sp = []
    for e, s in segments(t):
        p = en_word(s) if e else _zps(s).strip()
        if not e and sp and sp[-1][2] == len(ps) and s[0] == "一": p = re.sub(r"^ㄧ[24]", "ㄧ1", p)   # F1, C1: no tone sandhi on a digit
        if not p: continue
        if ps: ps += " " if ps[-1] in ",.!?;:…—" and p[0] not in ",.!?;:…—)”" else "" if p[0] in ",.!?;:…—)”" or ps[-1] in "(“" else "/"
        if e: sp.append((s, len(ps), len(ps) + len(p)))
        ps += p
    return (ps, sp) if spans else ps
def to_ids(ps, vocab): return [0] + [vocab[c] for c in ps if c in vocab] + [0]
