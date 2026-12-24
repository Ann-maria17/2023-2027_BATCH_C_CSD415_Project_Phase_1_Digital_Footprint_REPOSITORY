"""Configuration constants for the Over-Sharing Risk Scorer (milestone 1)."""

# Sensitivity weights from the base paper, Table 2.
SENSITIVITY_WEIGHTS = {
    "email": 0.183,
    "phone": 0.6,
    "address": 0.85,
    "gpe_loc": 0.4,
    "person": 0.3,
    "relationship": 0.5,
    "religious": 0.75,
    "political": 0.75,
    "workplace": 0.45,
}

# Zero-shot hypothesis wording for the optional model classifier.
# Edit these sentences to change what the model is asked.
HYPOTHESES = {
    "relationship": (
        "The writer mentions their own boyfriend, girlfriend, fiancé, husband or wife, "
        "or says they are single, engaged or married."
    ),
    "religious": "The writer says they follow or practise a religion.",
    "political": "The writer states their own political views or who they vote for.",
    "workplace": "The writer names their own employer, job or workplace.",
}

# Method used for each type by scripts/eval_classifier.py --classifier hybrid.
METHOD_BY_TYPE = {
    "email": "rules",
    "phone": "rules",
    "address": "rules",
    "relationship": "models",
    "workplace": "rules",
    "person": "models",
    "gpe_loc": "models",
    "political": "models",
    "religious": "models",
}

# Optional model classifier settings (used only by scripts/eval_classifier.py --classifier models).
MODEL_THRESHOLDS = {
    "relationship": 0.7,
    "religious": 0.7,
    "political": 0.7,
    "workplace": 0.7,
}
NER_MIN_SCORE = 0.8
ATTRIBUTE_TYPES = tuple(SENSITIVITY_WEIGHTS)
MAX_VISIBILITY = 8.0
# Normalised score < 0.10 low, < 0.30 moderate, else high. Chosen by scoring reference scenarios
# (see tests/test_bands.py); not validated against real users.
RISK_BANDS = (0.10, 0.30)
# Keyword lists for simple caption classifiers (case-insensitive phrase matching).
KEYWORD_LISTS = {
    "relationship": [
        "married",
        "i'm single",
        "im single",
        "engaged",
        "in a relationship",
        "girlfriend",
        "boyfriend",
        "fiancé",
        "fiancee",
        "husband",
        "wife",
        "dating",
        "it's complicated",
        "divorced",
    ],
    "religious": [
        "christian",
        "catholic",
        "muslim",
        "islam",
        "hindu",
        "buddhist",
        "sikh",
        "jewish",
        "atheist",
        "agnostic",
        "church",
        "temple",
        "mosque",
        "gurudwara",
        "bible verse",
        "quran",
    ],
    "political": [
        "democrat",
        "republican",
        "conservative",
        "liberal",
        "left-wing",
        "right-wing",
        "bjp",
        "congress party",
        "communist",
        "socialist",
        "election campaign",
        "voted for",
    ],
    "workplace": [
        "works at",
        "working at",
        "employed at",
        "joined as",
        "intern at",
        "proud to work at",
        "excited to join",
        "my team at",
        "colleagues at",
    ],
}

# Privacy scoping: ONLY these paths (relative to --export-dir) may be read.
# DMs (messages/) and personal_information/inbox/ are deliberately excluded
# because they were never publicly over-shared and fall outside this model.
WHITELISTED_EXPORT_FILES = (
    "your_instagram_activity/media/other_content.html",
    "your_instagram_activity/media/profile_photos.html",
    "your_instagram_activity/media/stories.html",
    "your_instagram_activity/comments/post_comments_1.html",
    "personal_information/personal_information/personal_information.html",
    "personal_information/personal_information/instagram_profile_information.html",
)

# HTML sources parsed into normalized post records for milestone 1.
POST_SOURCE_PATHS = (
    "your_instagram_activity/media/other_content.html",
    "your_instagram_activity/media/profile_photos.html",
    "your_instagram_activity/media/stories.html",
    "your_instagram_activity/comments/post_comments_1.html",
)

# Maps each parsed HTML path to a named export source.
# profile_info is whitelisted but not parsed yet.
SOURCE_BY_PATH = {
    "your_instagram_activity/media/other_content.html": "posts",
    "your_instagram_activity/media/profile_photos.html": "profile_photos",
    "your_instagram_activity/media/stories.html": "stories",
    "your_instagram_activity/comments/post_comments_1.html": "comments",
}
ALL_SOURCES = ("posts", "profile_photos", "stories", "comments", "profile_info")

# Visibility sub-score tuning (milestone 1 defaults).
# Paper scale: 1 = only the owner, 2 = friends, 3 = friends of friends, 4 = public.
ACCESSIBILITY_PUBLIC = 4
ACCESSIBILITY_PRIVATE = 2
# ASSUMPTION: posts, profile_photos and stories use 4 when the account is
# public and 2 when it is private. Comments always use 4.
SOURCE_ACCESSIBILITY_ALWAYS: dict[str, int] = {"comments": 4}
# Optional per-source override. Empty by default, so every source uses the
# account-level public/private value. Example: {"stories": 2}
SOURCE_ACCESSIBILITY_OVERRIDES: dict[str, int] = {}
DIFFICULTY_CAPTION_TEXT = 1.0
MODALITIES = ("caption", "ocr", "object", "scene")
DIFFICULTY_BY_MODALITY = {
    "caption": DIFFICULTY_CAPTION_TEXT,
    # TODO: placeholder value for OCR; confirm the real value with the guide.
    "ocr": 2.0,
    # TODO: placeholder value for object clues; confirm the real value.
    "object": 2.0,
}
# Image clue labels, copied from scripts/try_image_clues.py.
IMAGE_CLUE_MODEL = "openai/clip-vit-base-patch32"
IMAGE_CLUE_LABELS = [
    "a photo of an ID card",
    "a photo of a person in a school or work uniform",
    "a photo of a house name board or house number",
    "a photo of a vehicle number plate",
    "a photo of a recognisable landmark",
    "an ordinary everyday photo",
]
# Only accept the top label when its score is at least this value.
IMAGE_CLUE_ACCEPT_SCORE = 0.8
# Labels that add a scored attribute type (modality="object").
IMAGE_CLUE_ATTRIBUTE_BY_LABEL = {
    "a photo of a person in a school or work uniform": "workplace",
    "a photo of a house name board or house number": "address",
    "a photo of a recognisable landmark": "gpe_loc",
}
# Labels that only add a warning on the post card. They do not score.
IMAGE_CLUE_WARNING_BY_LABEL = {
    "a photo of an ID card": "ID card",
    "a photo of a vehicle number plate": "Number plate",
}
# ASSUMPTION: a close-friends story uses 2. The checked export (sample_export
# and fake fixtures) does not mark close-friends stories, so ingestion never
# sets audience to "close_friends" yet. Do not detect it by guessing.
AUDIENCE_ACCESSIBILITY: dict[str, int] = {"close_friends": 2}

# Generalized bell MFs: f(x) = 1 / (1 + |(x - c)/a| ** (2*b)), params (a, b, c).
# Table 3 prints c = 11.4 for Visibility "Medium", which is outside the [0,8] domain.
# 4.11 is assumed (Table 8 outputs cluster at 4.11). TODO: confirm with guide.
MEDIUM_VIS_C = 4.11

FUZZY_MF = {
    "accessibility": {
        "range": (0, 4),
        "sets": {
            "VL": (1.171, 11.8, 0),
            "L": (0.449, 7.73, 1.85),
            "M": (0.367, 5.439, 2.67),
            "H": (0.667, 14.28, 4),
        },
    },
    "difficulty": {
        "range": (0, 3),
        "sets": {
            "L": (1.16, 14.48, 0),
            "M": (0.492, 6.67, 1.81),
            "H": (0.5, 8.56, 3),
        },
    },
    "reliability": {
        "range": (0, 1),
        "sets": {
            "VL": (0.172, 18.1, 0.25),
            "L": (0.136, 19.2, 0.567),
            "M": (0.086, 13.2, 0.798),
            "H": (0.02, 12.3, 0.919),
            "VH": (0.132, 32, 1.08),
        },
    },
    "visibility": {
        "range": (0, 8),
        "sets": {
            "VL": (1, 11.2, 0.799),
            "L": (0.628, 7.59, 2.64),
            "M": (0.792, 23.6, MEDIUM_VIS_C),
            "H": (0.688, 12.3, 5.69),
            "VH": (1, 11.1, 7.608),
        },
    },
}

# Table 4: (accessibility, difficulty, reliability, visibility); None = X (any state)
FUZZY_RULES = [
    (None, None, "VH", "VH"),  # 1
    ("L", "L", "VL", "VL"),  # 2
    ("L", "M", "VL", "VL"),  # 3
    ("L", "H", "VL", "L"),  # 4
    ("VL", None, "VL", "VL"),  # 5
    ("VL", "L", "M", "L"),  # 6
    ("VL", "M", "M", "M"),  # 7
    ("VL", "H", "M", "M"),  # 8
    ("VL", None, "L", "VL"),  # 9
    ("VL", None, "H", "M"),  # 10
    ("L", None, "L", "L"),  # 11
    ("L", None, "M", "M"),  # 12
    ("L", None, "H", "M"),  # 13
    ("M", None, "VL", "L"),  # 14
    ("M", None, "L", "M"),  # 15
    ("M", "L", "M", "M"),  # 16
    ("M", "L", "H", "H"),  # 17
    ("M", "M", "H", "H"),  # 18
    ("M", "H", "H", "VH"),  # 19
    ("H", None, "VL", "L"),  # 20
    ("H", "L", "L", "L"),  # 21
    ("H", "M", "L", "L"),  # 22
    ("H", "H", "L", "M"),  # 23
    ("H", None, "M", "M"),  # 24
    ("H", None, "H", "H"),  # 25
]
