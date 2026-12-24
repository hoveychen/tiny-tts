"""English text -> phonemes / ids for the small English model (same symbol table as the current English release).
phonemize(text) -> str ; to_ids(phonemes) -> [0, ..., 0] ; steps(ids) -> model inputs, one per call, with the voice row to use.
Digits are spoken out first (7:45 -> seven forty five), then misaki US (dictionary, no transformer) with espeak for words missing
from the dictionary (Emily, Kevin ...), plus a small correction table.  Raises ValueError for text it cannot read (e.g. URLs).
Needs: misaki[en] (0.9.4), num2words, spaCy en_core_web_sm.  espeak's data dir must sit on a path < ~160 characters.
spacy-curated-transformers (pulled in by misaki[en]) breaks with torch 2.16 and is not needed: uninstall it if import fails."""
import re
from num2words import num2words
_S=["",";",":",",",".","!","?","","","—","…","\"","(",")","“","”"," ","̃","ʣ","ʥ","ʦ","ʨ","ᵝ","ꭧ","A","I","","","","","","O","","Q","","S","T","","","W","","Y","ᵊ","a","b","c","d","e","f","","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z","ɑ","ɐ","ɒ","æ","","","β","ɔ","ɕ","ç","","ɖ","ð","ʤ","ə","","ɚ","ɛ","ɜ","","","ɟ","","ɡ","","","","","","","ɥ","","ɨ","ɪ","ʝ","","","","","","","ɯ","ɰ","ŋ","ɳ","ɲ","ɴ","ø","","ɸ","θ","œ","","","ɹ","","ɾ","ɻ","","ʁ","ɽ","ʂ","ʃ","ʈ","ʧ","","ʊ","ʋ","","ʌ","ɣ","ɤ","","χ","ʎ","","","","ʒ","ʔ","","","","","","","","ˈ","ˌ","ː","","","","ʰ","","ʲ","","","","","↓","","→","↗","↘","","","","ᵻ"]
V={c:i for i,c in enumerate(_S) if c}
STR="ˈˌ"; PUN=set(' .,!?;:—…"“”()')
W=lambda n,**k:num2words(n,**k).replace("-"," ").replace(",","")
# words that misaki's dictionary or espeak gets wrong (US pronunciation)
LEX={"PhD":"pˌiˌAʧdˈi","Olivia":"əlˈɪviə","Kaitlyn":"kˈAtlɪn","Caitlin":"kˈAtlɪn","Uber":"ˈubəɹ","Maria":"məɹˈiə","Caleb":"kˈAləb","Priya":"pɹˈiə",
     "Nguyen":"wˈɪn","Ava":"ˈAvə","Ahmed":"ˈɑmɛd","Juan":"wˈɑn","Jose":"hOzˈA","Diego":"diˈAɡO","Zachary":"zˈækəɹi","Ferrari":"fəɹˈɑɹi",
     "Evelyn":"ˈɛvəlɪn","Douglas":"dˈʌɡləs","Lucas":"lˈukəs","Jacqueline":"ʤˈækwəlɪn","Wang":"wˈæŋ","Kowalski":"kəwˈɔlski","Diaz":"dˈiɑz","Reyes":"ɹˈAəs",
     "Beethoven":"bˈAtˌOvən","Luisa":"luˈisə","Karen":"kˈɛɹən","Torres":"tˈɔɹəs","Anna":"ˈænə"}
_LX=re.compile(r"(?<![A-Za-z\[])("+"|".join(map(re.escape,sorted(LEX,key=len,reverse=True)))+r")('s)?(?![A-Za-z])")
_G=None
def _g():
    global _G
    if _G is None:
        from misaki import en,espeak
        class FB(espeak.EspeakFallback):
            def __call__(s,tk):
                p,r=super().__call__(tk)
                if p: p=re.sub("ɹ([ˈˌ]?)ɹ",r"\1ɹ",p).replace(" ","").replace("æɹ","ɛɹ")
                return p,r
        _G=en.G2P(trf=False,british=False,fallback=FB(british=False))
    return _G
def year(n):
    if 2000<=n<=2009 or n%1000==0: return W(n)
    a,b=divmod(n,100); return W(a)+" "+("hundred" if b==0 else ("oh " if b<10 else "")+W(b))
def num(s):
    s=s.replace(",",""); a,_,b=s.partition("."); return W(int(a))+(" point "+" ".join(W(int(c)) for c in b) if b else "")
def _dec(m):
    n=int(m[1]); w=(year(n) if n>=1000 else W(n)).split(); l=w[-1]; w[-1]=l[:-1]+"ies" if l[-1]=="y" else l+"s"; return " ".join(w)
def expand(t):
    """digits -> spoken words; None when something is not covered"""
    t=t.replace("’","'").replace("‘","'").replace("“",'"').replace("”",'"')
    t=re.sub(r"(?<=\w) ?& ?(?=\w)"," and ",t)
    t=re.sub(r"\$(\d[\d,]*)\.(\d\d)\b",lambda m:f"{W(int(m[1].replace(',','')))} dollars and {W(int(m[2]))} cents",t)
    t=re.sub(r"\$(\d[\d,]*(?:\.\d+)?) (million|billion|trillion|thousand)",lambda m:f"{num(m[1])} {m[2]} dollars",t)
    t=re.sub(r"\$(\d[\d,]*)(?![\d.]*\d)",lambda m:W(int(m[1].replace(",","")))+(" dollar" if m[1]=="1" else " dollars"),t)
    t=re.sub(r"(\d[\d,]*(?:\.\d+)?)\s?%",lambda m:num(m[1])+" percent",t)
    t=re.sub(r"\b(\d{1,2}):(\d\d)(?= ?[AaPp]\.?[Mm]\b)",lambda m:W(int(m[1]))+("" if m[2]=="00" else " "+("oh " if m[2][0]=="0" else "")+W(int(m[2]))),t)
    t=re.sub(r"\b(\d{1,2}):(\d\d)\b",lambda m:W(int(m[1]))+(" o'clock" if m[2]=="00" else " "+("oh " if m[2][0]=="0" else "")+W(int(m[2]))),t)
    t=re.sub(r"\b(\d+)(st|nd|rd|th)\b",lambda m:W(int(m[1]),to="ordinal"),t)
    t=re.sub(r"\b(1[1-9]\d0|20\d0|[2-9]0)'?s\b",_dec,t)
    t=re.sub(r"\b(1[1-9]\d\d|20\d\d)\b(?![,.]\d)",lambda m:year(int(m[1])),t)
    t=re.sub(r"(?<![\w.,\-/])(\d{1,3}(?:,\d{3})+|\d{1,6})(\.\d+)?(?![\w/\-]|[.,:]\d)",lambda m:num(m[0]),t)
    return None if re.search(r"[\d$%&@#+=/\\<>*_~^|{}\[\]]",t) else t
_poss=lambda p:"ᵻz" if p[-1] in "szʃʒʧʤ" else "s" if p[-1] in "ptkfθ" else "z"
def tokens(x):
    """x = expanded text -> (phoneme string, misaki tokens)"""
    return _g()(_LX.sub(lambda m:f"[{m[0]}](/{LEX[m[1]]}{_poss(LEX[m[1]]) if m[2] else ''}/)",x))
def phonemize(t):
    x=expand(t)
    if x is None: raise ValueError("cannot read: "+t)
    p,_=tokens(x); p=p.rstrip(); bad={c for c in p if c not in V}
    if bad: raise ValueError(f"no phonemes for part of: {t} {bad}")
    return p
def to_ids(ps): return [0]+[V[c] for c in ps]+[0]
_END={V["."]:0,V["…"]:0,V["?"]:1,V["!"]:2}
def rows(ids):
    """voice row per token = type of its own sentence: 0 for . and …, 1 for ?, 2 for !  (row of the voice file, 3x224)"""
    y=[0]*len(ids); k=None
    for i in range(len(ids)-1,-1,-1):
        c=ids[i]
        if c in _END and not (i+1<len(ids) and ids[i+1] in _END): k=_END[c]
        y[i]=k
    last=next((r for r in reversed(y) if r is not None),0)
    return [last if r is None else r for r in y]
def steps(ids,size=8,ahead=8):
    """yield (phoneme_chunk, commit_len, voice_row): feed in order, carrying the model state; a chunk never spans two sentence types"""
    y=rows(ids); i=0
    while i<len(ids):
        c=1
        while c<size and i+c<len(ids) and y[i+c]==y[i]: c+=1
        yield ids[i:i+c+ahead],c,y[i]; i+=c
if __name__=="__main__":
    import sys
    for l in sys.argv[1:] or ["Emily and Kevin left at 7:45.","Olivia got her PhD in 1998, and it cost $15.50!"]: print(l,"->",expand(l),"->",phonemize(l))
