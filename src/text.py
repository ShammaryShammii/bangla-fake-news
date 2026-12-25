"""Cleaning of Bangla text. The SAME function is used in training and in the app."""
import html
import re
import unicodedata

from src.config import MAX_WORDS

# Names of the websites in the dataset, plus phrases only those sites use. If they
# stayed in the text, the model could learn "this is from site X" instead of
# learning how fake news is written. (Found by inspecting the raw files.)
SOURCE_MARKERS = [
    # satire / fake sites
    "দৈনিক মতিকণ্ঠ", "দৈনিক মতিকন্ঠ", "মতিকণ্ঠ", "মতিকন্ঠ", "নিজস্ব মতিবেদক", "মতিবেদক",
    "ইআরকি", "আরকি ডেস্ক", "eআরকি", "eআরকির", "চ্যানেল ঢাকা", "চ্যানেলঢাকা", "বেঙ্গল বিটস", "বেঙ্গলবিটস",
    # mainstream sites
    "কালের কণ্ঠ", "কালের কন্ঠ", "জাগো নিউজ", "জাগোনিউজ", "বাংলানিউজ", "বাংলা ট্রিবিউন",
    "যুগান্তর", "ঢাকাটাইমস", "ঢাকা টাইমস", "ইত্তেফাক", "সময় নিউজ", "সময় সংবাদ", "নয়া দিগন্ত",
    "বিডিনিউজ", "প্রথম আলো", "বিডি২৪লাইভ", "রাইজিংবিডি", "জনকণ্ঠ", "জনকন্ঠ",
    "বাংলাদেশ প্রতিদিন", "চ্যানেল আই", "সমকাল", "ইনডিপেনডেন্ট", "আরটিএনএন",
    "দ্য রিপোর্ট", "মানবজমিন", "ভোরের কাগজ",
    # reporter bylines and page furniture
    "নিজস্ব প্রতিবেদক", "স্টাফ রিপোর্টার", "স্টাফ রিপোর্টার", "আরো সংবাদ", "আরও সংবাদ",
]


def _nfc(text):
    # Bangla letters such as য় can be stored in two ways that look identical.
    # NFC gives every letter one single form, so equal words are really equal.
    return unicodedata.normalize("NFC", text)


# The marker is removed as a whole word, together with any ending ("যুগান্তরের", "মতিকণ্ঠকে").
_MARKERS = re.compile(
    "(?<![\u0980-\u09ff])(?:"
    + "|".join(sorted((re.escape(_nfc(m)) for m in SOURCE_MARKERS), key=len, reverse=True))
    + ")[\u0980-\u09e3]*")
# All authentic articles date from September-October 2018, so month names would tell the
# model the collection period instead of anything about truth. ("মে" is skipped: too ambiguous.)
_MONTHS = re.compile(
    "(?<![\u0980-\u09ff])(?:জানুয়ারি|জানুয়ারী|ফেব্রুয়ারি|ফেব্রুয়ারী|মার্চ|এপ্রিল|জুন|জুলাই|আগস্ট|আগষ্ট|অগাস্ট|"
    "সেপ্টেম্বর|সেপ্টেম্বর|অক্টোবর|নভেম্বর|ডিসেম্বর)(?:ের|এর|র|ে|টে|েই|েও|য়ের)?(?![\u0980-\u09ff])")
_URL = re.compile(r"(https?://|www\.)\S+|\S+@\S+")
_TAG = re.compile(r"<[^>]{1,200}>")
_BYLINE_END = re.compile(r"/\s?[^/\s]{1,15}(\s[^/\s]{1,10})?\s*$")      # "... /এএইচ"
_ZERO_WIDTH = re.compile("[\u200b-\u200f\ufeff]")
_NOT_BANGLA_LETTER = re.compile("[^\u0981-\u0983\u0985-\u09b9\u09bc-\u09ce\u09d7\u09dc-\u09e3\u09f0\u09f1]+")


def clean_text(text, max_words=MAX_WORDS, remove_sources=True):
    """Return space-separated Bangla words: no links, names of sites, digits or Latin."""
    text = _nfc(html.unescape(str(text)))
    text = _ZERO_WIDTH.sub("", text)
    text = _URL.sub(" ", _TAG.sub(" ", text))
    if remove_sources:
        text = _BYLINE_END.sub(" ", text)
        text = _MONTHS.sub(" ", _MARKERS.sub(" ", text))
    text = _NOT_BANGLA_LETTER.sub(" ", text)
    return " ".join(text.split()[:max_words])


def combine(headline, content, **kwargs):
    """Clean headline and body, then join them into the one text the model reads."""
    head = clean_text(headline, **kwargs)
    body = clean_text(content, **kwargs)
    return f"{head} {body}".strip()


def letters_only(text):
    """Spaceless version of a text, used to find copies of the same article."""
    return _NOT_BANGLA_LETTER.sub("", _nfc(_ZERO_WIDTH.sub("", str(text))))
