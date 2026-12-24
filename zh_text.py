"""Chinese text -> phoneme string / ids for the zh models. Needs misaki[zh].
normalize(): written numbers -> spoken Chinese (own rules, then misaki's bundled TextNormalizer, which ZHG2P 1.1 does not call).
English words are still dropped (the model has no English sounds)."""
import re
_CNT = "个|斤|公斤|次|天|年|位|条|张|件|只|本|杯|瓶|块|小时|分钟|周|点|种|家|辆|台|把|双|对|口|岁|米|公里|千克|元|万|倍|套|份|包|盒|座|间|趟|场|名"
def _pre(t):
    t = t.translate({ord(c): ord(c) - 0xFEE0 for c in "０１２３４５６７８９％．／－："})
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    t = re.sub(r"(?<!\d)(\d{4})[/.](\d{1,2})[/.](\d{1,2})(?!\d)", r"\1年\2月\3日", t)
    t = re.sub(r"[￥¥]\s*(\d+(?:\.\d+)?)(万|亿)?", r"\1\2元", t)
    t = re.sub(r"(比分[^\d，。]{0,4}\d+):(\d+)", r"\1比\2", t)
    t = re.sub(r"(?<![\d:])(\d):(\d)(?![\d:])", r"\1比\2", t)
    t = re.sub(r"(?<!\d)([5-9])0后(?![来天面边续]|的\d)", lambda m: "零一二三四五六七八九"[int(m[1])] + "零后", t)
    t = re.sub(r"(?<!\d)00后(?![来天面边续])", "零零后", t)
    t = re.sub(rf"(?<![\d.:/\-第~])2(?=(?:{_CNT}))(?!年级|点\d)", "两", t)
    return t
_tn = _g = None
def normalize(t):
    global _tn
    if _tn is None:
        from misaki.zh_normalization.text_normalization import TextNormalizer
        _tn = TextNormalizer()
    return _tn.normalize_sentence(_pre(t))
def phonemize(t):
    global _g
    if _g is None:
        from misaki import zh
        _g = zh.ZHG2P(version="1.1", en_callable=None)
    s = normalize(t); ps = _g(s)[0]
    if re.search(r"还得(?![清起了上])", s): ps = re.sub(r"ㄏㄞ2(/?)ㄉㄜ5", r"ㄏㄞ2\1ㄉㄟ3", ps)
    return ps
def to_ids(ps, vocab): return [0] + [vocab[c] for c in ps if c in vocab] + [0]
